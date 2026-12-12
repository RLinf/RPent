// Copyright 2026 The RPent Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <libobsensor/ObSensor.hpp>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/prctl.h>
#include <unistd.h>
#include <cstdlib>
#include <jpeglib.h>
#include <vector>

volatile std::sig_atomic_t stopping = 0;
void stop(int) { stopping = 1; }

// The SDK rotates YUYV frames, but passes compressed MJPEG frames through.
std::vector<unsigned char> encode_color(const std::shared_ptr<ob::ColorFrame> &frame) {
    const auto width = frame->getWidth(), height = frame->getHeight();
    if (frame->getFormat() != OB_FORMAT_YUYV || width % 2 || frame->getDataSize() != width * height * 2)
        throw std::runtime_error("Unexpected Femto YUYV frame layout");
    jpeg_compress_struct enc{};
    jpeg_error_mgr err{};
    enc.err = jpeg_std_error(&err);
    jpeg_create_compress(&enc);
    unsigned char *encoded = nullptr;
    unsigned long length = 0;
    jpeg_mem_dest(&enc, &encoded, &length);
    enc.image_width = width;
    enc.image_height = height;
    enc.input_components = 3;
    enc.in_color_space = JCS_YCbCr;
    jpeg_set_defaults(&enc);
    jpeg_set_quality(&enc, 90, TRUE);
    jpeg_start_compress(&enc, TRUE);
    std::vector<unsigned char> row(width * 3);
    while (enc.next_scanline < height) {
        auto src = static_cast<const unsigned char *>(frame->getData()) + enc.next_scanline * width * 2;
        for (unsigned x = 0; x < width; x += 2, src += 4) {
            row[3*x] = src[0];
            row[3*x+3] = src[2];
            row[3*x+1] = row[3*x+4] = src[1];
            row[3*x+2] = row[3*x+5] = src[3];
        }
        JSAMPROW scanline = row.data();
        jpeg_write_scanlines(&enc, &scanline, 1);
    }
    jpeg_finish_compress(&enc);
    jpeg_destroy_compress(&enc);
    std::vector<unsigned char> result(encoded, encoded + length);
    std::free(encoded);
    return result;
}

void save_frame(const std::string &path, const std::shared_ptr<ob::Frame> &frame) {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char *>(frame->getData()), frame->getDataSize());
    if (!out) throw std::runtime_error("Could not write " + path);
}

void save_snapshot(const std::string &prefix, const std::shared_ptr<ob::FrameSet> &frames,
                   const std::shared_ptr<ob::ColorFrame> &color, ob::Align &align,
                   const OBCameraIntrinsic &k, const OBCameraDistortion &d, uint64_t timestamp,
                   const std::vector<unsigned char> &jpeg, bool rgb_only = false) {
    std::ofstream image(prefix + ".jpg", std::ios::binary);
    image.write(reinterpret_cast<const char *>(jpeg.data()), jpeg.size());
    image.close();
    if (!image) throw std::runtime_error("Could not write Femto JPEG");
    std::ofstream meta(prefix + "_native.json.tmp");
    meta << std::setprecision(12) << "{\"monotonic_ns\":" << timestamp;
    if (!rgb_only) {
        const auto aligned_frame = align.process(frames);
        if (!aligned_frame) throw std::runtime_error("SDK depth alignment returned no frame");
        const auto depth = aligned_frame->as<ob::FrameSet>()->getDepthFrame();
        if (!depth || depth->getWidth() != color->getWidth() ||
            depth->getHeight() != color->getHeight())
            throw std::runtime_error("Aligned depth dimensions do not match color");
        save_frame(prefix + "_sdk_d2c_u16.bin", depth);
        meta << ",\"color_intrinsics\":[" << k.fx << ',' << k.fy << ',' << k.cx << ',' << k.cy
             << "],\"color_distortion\":[" << d.k1 << ',' << d.k2 << ','
             << d.p1 << ',' << d.p2 << ',' << d.k3 << ',' << d.k4 << ','
             << d.k5 << ',' << d.k6 << "],\"d2c_scale_mm\":" << depth->getValueScale();
    }
    meta << '}';
    meta.close();
    if (!meta || std::rename((prefix + "_native.json.tmp").c_str(),
                             (prefix + "_native.json").c_str()))
        throw std::runtime_error("Could not publish Femto snapshot");
}

int main(int argc, char **argv) {
    if (argc != 4 && argc != 5 && argc != 7) return 2;
    const std::string mode = argc >= 5 ? argv[4] : "";
    const bool snapshot_only = mode == "--snapshot";
    const bool mjpeg = mode == "--mjpeg";
    const bool on_request = mode == "--on-request";
    if (argc >= 5 && !snapshot_only && !mjpeg && !on_request) return 2;
    if (argc == 7 && (std::string(argv[5]) != "--rotation-deg" ||
                      (std::string(argv[6]) != "0" && std::string(argv[6]) != "180"))) return 2;
    const bool inverted = argc == 7 && std::string(argv[6]) == "180";
    const auto rotation = inverted ? OB_ROTATE_DEGREE_180 : OB_ROTATE_DEGREE_0;
    const auto parent = getppid();
    std::signal(SIGTERM, stop);
    prctl(PR_SET_PDEATHSIG, SIGTERM);
    if (parent == 1 || getppid() != parent) return 1;
    try {
        const std::string folder = argv[3], request = folder + "/snapshot.request";
        // Keep SDK console output on the capture log, including during enumeration.
        // Only our timestamp/size headers and JPEG bytes go to the original pipe.
        std::unique_ptr<FILE, decltype(&std::fclose)> frames_out(nullptr, &std::fclose);
        if (!snapshot_only) {
            frames_out.reset(fdopen(dup(STDOUT_FILENO), "wb"));
            if (!frames_out || dup2(STDERR_FILENO, STDOUT_FILENO) < 0)
                throw std::runtime_error("Could not isolate the Femto frame stream");
        }
        ob::Context::setLoggerSeverity(OB_LOG_SEVERITY_ERROR);
        ob::Context::setExtensionsDirectory(argv[1]);
        ob::Context context;
        // The USB node can appear before hot-plug enumeration reaches the SDK.
        const std::string serial = argv[2];
        std::shared_ptr<ob::Device> device;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
        do {
            auto devices = context.queryDeviceList();
            for (uint32_t i = 0; i < devices->getCount(); ++i) {
                if (serial == devices->getSerialNumber(i)) {
                    device = devices->getDevice(i);
                    break;
                }
            }
            if (!device && !stopping) usleep(250000);
        } while (!device && !stopping && std::chrono::steady_clock::now() < deadline);
        if (stopping) return 0;
        if (!device) throw std::runtime_error("Orbbec SDK timed out waiting for camera " + serial);
        ob::Pipeline pipeline(device);
        auto config = std::make_shared<ob::Config>();
        auto color_profile = pipeline.getStreamProfileList(OB_SENSOR_COLOR)
            ->getVideoStreamProfile(1280, 720, OB_FORMAT_YUYV, 30);
        auto depth_profile = pipeline.getStreamProfileList(OB_SENSOR_DEPTH)
            ->getVideoStreamProfile(640, 576, OB_FORMAT_Y16, 30);
        // Retain rays in the optical frame used for camera-to-base calibration.
        // A half turn maps (u,v) to (width-1-u, height-1-v).
        auto k = color_profile->getIntrinsic();
        const auto d = color_profile->getDistortion();
        if (inverted) {
            k.fx = -k.fx;
            k.fy = -k.fy;
            k.cx = color_profile->getWidth() - 1 - k.cx;
            k.cy = color_profile->getHeight() - 1 - k.cy;
        }
        config->enableStream(color_profile);
        config->enableStream(depth_profile);
        config->setFrameAggregateOutputMode(OB_FRAME_AGGREGATE_OUTPUT_ALL_TYPE_FRAME_REQUIRE);
        ob::Align align(OB_STREAM_COLOR);
        for (auto property : {OB_PROP_COLOR_ROTATE_INT, OB_PROP_DEPTH_ROTATE_INT}) {
            if (!device->isPropertySupported(property, OB_PERMISSION_READ_WRITE))
                throw std::runtime_error("Femto RGB-D rotation property unavailable: " + std::to_string(property));
        }
        for (auto property : {OB_PROP_COLOR_ROTATE_INT, OB_PROP_DEPTH_ROTATE_INT}) {
            device->setIntProperty(property, rotation);
            if (device->getIntProperty(property) != rotation)
                throw std::runtime_error("Femto RGB-D rotation readback failed");
        }
        pipeline.start(config);
        pipeline.enableFrameSync();
        unsigned misses = 0;
        while (!stopping) {
            auto frames = pipeline.waitForFrameset(1000);
            if (stopping) break;
            if (!frames || !frames->getColorFrame() || !frames->getDepthFrame()) {
                if (++misses >= 10) throw std::runtime_error("No matched RGB-D frames for 10 reads");
                continue;
            }
            misses = 0;
            const auto color = frames->getColorFrame();
            if (on_request && access(request.c_str(), F_OK) != 0) continue;
            const auto jpeg = encode_color(color);
            timespec clock{};
            clock_gettime(CLOCK_MONOTONIC, &clock);
            const uint64_t timestamp = uint64_t(clock.tv_sec) * 1000000000 + clock.tv_nsec;
            if (!snapshot_only) {
                const size_t size = jpeg.size();
                if (!on_request && ((!mjpeg && std::fprintf(frames_out.get(), "%llu %zu\n",
                                 static_cast<unsigned long long>(timestamp), size) < 0) ||
                    std::fwrite(jpeg.data(), 1, size, frames_out.get()) != size ||
                    std::fflush(frames_out.get()) != 0))
                    throw std::runtime_error("Could not write the Femto frame stream");

                // Only align and save depth when RPent requests a snapshot.
                std::ifstream pending(request);
                std::string token;
                if (!(pending >> token)) continue;
                std::string format;
                pending >> format;
                pending.close();
                if (token.find_first_not_of("0123456789") != std::string::npos)
                    throw std::runtime_error("Invalid snapshot token");
                if (timestamp < std::stoull(token)) continue;
                std::remove(request.c_str());
                save_snapshot(folder + "/" + token + "/femto", frames, color, align,
                              k, d, timestamp, jpeg, format == "rgb");
            } else {
                save_snapshot(folder + "/femto", frames, color, align, k, d, timestamp, jpeg);
                break;
            }
        }
        pipeline.stop();
    } catch (const std::exception &exc) {
        if (!stopping) {
            std::cerr << exc.what() << '\n';
            return 1;
        }
    }
}

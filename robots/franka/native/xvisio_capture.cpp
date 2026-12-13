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

// Persistent image-only SDK bridge. No SLAM, depth or robot connection.
#include <xv-sdk.h>
#include <condition_variable>
#include <mutex>
#include <fstream>
#include <iostream>
#include <chrono>
#include <cstdio>
int main(int argc, char** argv) {
    if (argc != 3) return 2;
    auto devices = xv::getDevices(5.0);
    auto it = devices.find(argv[1]);
    if (it == devices.end()) { std::cerr << "XVisio serial not found\n"; return 3; }
    auto camera = it->second->colorCamera();
    if (!camera) return 4;
    camera->setResolution(xv::ColorCamera::Resolution::RGB_1280x720);
    std::mutex mutex;
    std::condition_variable cv;
    xv::ColorImage latest{};
    unsigned long sequence = 0;
    auto callback = camera->registerCallback([&](const xv::ColorImage& image) {
        std::lock_guard<std::mutex> lock(mutex);
        latest = image; ++sequence; cv.notify_all();
    });
    if (!camera->start()) return 5;
    { std::ofstream ready(argv[2]); ready << "ready\n"; }
    std::string path;
    while (std::getline(std::cin, path)) {
        xv::ColorImage image;
        {
            std::unique_lock<std::mutex> lock(mutex);
            auto previous = sequence;
            if (!cv.wait_for(lock, std::chrono::seconds(10), [&]{return sequence > previous;})) {
                std::cerr << "XVisio frame timeout\n"; break;
            }
            image = latest;
        }
        std::ofstream out(path + ".tmp", std::ios::binary);
        out << static_cast<int>(image.codec) << " " << image.width << " " << image.height << " " << image.dataSize << "\n";
        out.write(reinterpret_cast<const char*>(image.data.get()), image.dataSize);
        out.close();
        if (std::rename((path + ".tmp").c_str(), path.c_str()) != 0) break;
    }
    camera->stop(); camera->unregisterCallback(callback);
}

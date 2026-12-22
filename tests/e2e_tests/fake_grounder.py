# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Grounder role service that always points at the image center."""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

app = FastAPI()


@app.get("/health")
def health() -> dict[str, bool]:
    return {"ok": True}


@app.post("/rpc")
async def rpc(request: Request) -> JSONResponse:
    # A 415 makes RoleRpcTransport fall back from msgpack to JSON.
    if request.headers.get("content-type") != "application/json":
        return JSONResponse({"error": "expected application/json"}, 415)
    call = await request.json()
    if call["method"] == "grounder.describe":
        return JSONResponse({"result": {"role": "grounder"}})
    if call["method"] == "grounder.ground":
        height, width = call["kwargs"]["image"]["shape"][:2]
        point = [width // 2, height // 2]
        return JSONResponse({"result": {"found": True, "point_xy": point}})
    return JSONResponse({"error": f"unknown method: {call['method']}"}, 400)

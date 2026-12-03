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

// Keep rc2's provider registration and replace only the external OAuth exchange.
import assert from 'node:assert/strict';

export const inject = ['authorization'];

export function apply(ctx, config) {
  globalThis.fetch = () => { throw new Error('Unexpected network call during offline login'); };
  if (config.outcome === 'no_flow') {
    // Advance just the missing-flow deadline check after one registration poll.
    const now = Date.now;
    let polled = false;
    ctx.authorization.describe = () => {
      if (polled) {
        Date.now = () => now() + 60_000;
        queueMicrotask(() => { Date.now = now; });
      }
      polled = true;
      return undefined;
    };
  }
  ctx.authorization.begin = async ({ key, method, interaction }) => {
    assert.equal(key, 'llm-pi-ai/openai-codex');
    assert.ok(ctx.authorization.describe(key));
    assert.equal(method, 'oauth');
    const options = [{ id: 'browser' }];
    if (config.outcome !== 'no_device') options.push({ id: 'device_code' });
    const choice = await interaction.prompt({ kind: 'select', options });
    assert.equal(choice, 'device_code');
    interaction.notify({ url: 'https://example.invalid/device', code: 'TEST-CODE' });
    if (config.outcome === 'eof') {
      process.stderr.write('fixture ended access_token=PRIVATE_TEST_VALUE\n', () => process.exit(7));
      return new Promise(() => {});
    }
    if (config.outcome === 'error') {
      throw Object.assign(new Error('Private provider response'), { code: 'TEST_DENIED' });
    }
    if (config.outcome === 'private_error') {
      throw Object.assign(new Error('Private provider response'), {
        name: 'provider access_token=PRIVATE_TEST_NAME', code: 'Bearer PRIVATE_TEST_CODE',
      });
    }
    return { status: config.outcome === 'cancelled' ? 'cancelled' : 'authorized' };
  };
  ctx.provide('rpentLoginTestReady', true);
}

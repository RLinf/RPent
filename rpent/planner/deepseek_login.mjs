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

// Run a configuration-time sign-in through the runtime's own credential store.
// No agent session or model request is created by this plugin.
export const inject = ['authorization'];

export function apply(ctx) {
  const emit = (event) => process.stderr.write('RPENT_DSH_LOGIN ' + JSON.stringify(event) + '\n');
  void (async () => {
    const key = 'llm-pi-ai/openai-codex';
    try {
      const deadline = Date.now() + 30000;
      while (!ctx.authorization.describe(key)) {
        if (Date.now() >= deadline) {
          throw Object.assign(new Error('Authorization flow unavailable'), { code: 'AUTH_FLOW_UNAVAILABLE' });
        }
        await new Promise(resolve => setTimeout(resolve, 100));
      }
      const result = await ctx.authorization.begin({
        key,
        method: 'oauth',
        interaction: {
          notify(notice) {
            if (notice.url && notice.code) {
              emit({event: 'device_code', url: notice.url, code: notice.code});
            }
          },
          async prompt(prompt) {
            if (prompt.kind === 'select' && prompt.options?.some(option => option.id === 'device_code')) {
              return 'device_code';
            }
            throw Object.assign(new Error('Device-code login is unavailable'), { code: 'DEVICE_CODE_UNAVAILABLE' });
          },
        },
      });
      emit({event: 'settled', status: result.status});
    } catch (error) {
      // Provider exceptions can contain response bodies. Keep credentials out
      // of CLI output by reporting only the error class and stable code.
      const name = error?.name;
      const code = error?.code;
      emit({
        event: 'error',
        name: typeof name === 'string' && /^[A-Za-z][A-Za-z0-9]{0,63}$/.test(name) ? name : 'Error',
        code: typeof code === 'string' && /^[A-Za-z][A-Za-z0-9_]{0,63}$/.test(code) ? code : 'LOGIN_FAILED',
      });
    }
  })();
}

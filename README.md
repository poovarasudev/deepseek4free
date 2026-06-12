# deepseek4free

An **OpenAI-compatible** Python client for the DeepSeek **web** chat
(`chat.deepseek.com`). Reverse-engineered and unofficial — it speaks to the same
endpoints the web app uses (bearer token + WASM proof-of-work + Cloudflare
cookies), but exposes them through the familiar `openai>=1.0` surface so it drops
into existing apps with a one-line import change.

> ⚠️ Unofficial. This is not the paid DeepSeek Platform API. It depends on the
> web app's private endpoints and may break when they change. Use responsibly and
> in line with DeepSeek's terms.

## Why this exists

It standardises DeepSeek web access into a single installable package that any
Python app can share:

- 🔌 **Drop-in OpenAI shape** — `client.chat.completions.create(...)` with
  streaming, `reasoning_content`, and `model_dump()`.
- ⚡ **Sync and async** — `DeepSeek` and `AsyncDeepSeek`, structurally identical.
- 🧱 **Lightweight core** — only `curl_cffi`, `wasmtime`, `numpy`. The heavy
  browser/Cloudflare bypass is an **optional** extra, kept out of the request path.
- 🍪 **Pluggable cookies** — inject Cloudflare cookies from a dict, env var, file,
  or callable. Containers never need a browser.
- 🧵 **Native mode** — opt-in `client.sessions` API for DeepSeek's stateful,
  threaded conversations and raw thinking stream.

## Install

It is **not published to PyPI** — install straight from the public repo:

```bash
# Core (lightweight, works in any container)
pip install "git+https://github.com/yourusername/deepseek4free.git"

# + local Cloudflare cookie capture (needs a real browser on the host)
pip install "deepseek4free[browser] @ git+https://github.com/yourusername/deepseek4free.git"
```

Pin a release for reproducibility: append `@v0.2.0` (a tag) or `@<commit-sha>`.

For local development:

```bash
pip install -e ".[dev]"
pytest
```

## Authentication

You need a DeepSeek auth token from the web app. In the browser console on
[chat.deepseek.com](https://chat.deepseek.com) (logged in):

```js
JSON.parse(localStorage.getItem("userToken")).value
```

Set it via env var (recommended) or pass it directly:

```bash
export DEEPSEEK_AUTH_TOKEN="your-token"
```

See [`.env.example`](.env.example) for all supported environment variables.

## Quick start

```python
from deepseek4free import DeepSeek

# from openai import OpenAI  ->  from deepseek4free import DeepSeek
client = DeepSeek(auth_token="...")            # or DEEPSEEK_AUTH_TOKEN env var

resp = client.chat.completions.create(
    model="deepseek-chat",
    messages=[{"role": "user", "content": "What is Python?"}],
)
print(resp.choices[0].message.content)
```

### Streaming + reasoning

```python
stream = client.chat.completions.create(
    model="deepseek-reasoner",      # reasoner => thinking on by default
    messages=[{"role": "user", "content": "Explain quantum computing"}],
    stream=True,
    # search=True,                  # optional web search
)
for chunk in stream:
    delta = chunk.choices[0].delta
    if delta.reasoning_content:     # DeepSeek's thinking tokens
        print(delta.reasoning_content, end="")
    if delta.content:
        print(delta.content, end="")
```

`thinking` and `search` can also be passed via `extra_body={"thinking": True,
"search": True}` for tools that only forward that field.

### Async

```python
from deepseek4free import AsyncDeepSeek

async with AsyncDeepSeek(auth_token="...") as client:
    resp = await client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": "Hello"}],
    )
    print(resp.choices[0].message.content)
```

More in [`examples/`](examples/).

## How the OpenAI mapping works

DeepSeek's web API is **stateful** (history lives server-side behind a session
id). OpenAI's API is **stateless**. To bridge them, every
`chat.completions.create(messages=[...])` call starts a fresh DeepSeek session and
replays the conversation as one role-tagged prompt — so each call is
self-contained and no hidden state leaks between apps sharing a token. DeepSeek's
thinking stream is surfaced as `reasoning_content` (its own official-API name).

Need true server-side threading instead? Use the native API:

```python
session_id = client.sessions.create()
for event in client.sessions.completion(session_id, "Hi", thinking=True):
    print(event.content, end="")   # event.kind is "thinking" or "content"
```

## Cloudflare cookies

The web edge sits behind Cloudflare, which needs a `cf_clearance` cookie. Cookie
**capture** needs a browser; cookie **use** does not. So the two are decoupled —
capture out-of-band, then inject.

**Capture** (with the `[browser]` extra, on a machine with Chrome/Chromium):

```bash
deepseek4free-cookies -o cookies.json
```

**Inject** into the client — pick whichever fits your deployment:

```python
from deepseek4free import DeepSeek, FileCookieProvider

# 1. From the captured file
client = DeepSeek(cookies=FileCookieProvider("cookies.json"))

# 2. From a plain dict
client = DeepSeek(cookies={"cf_clearance": "..."})

# 3. From an env var (great for Docker): set DEEPSEEK_COOKIES to JSON
client = DeepSeek()    # auto-reads DEEPSEEK_COOKIES / DEEPSEEK_COOKIES_FILE

# 4. From any callable (e.g. fetch from a secrets store / sidecar)
client = DeepSeek(cookies=lambda: fetch_cookies_somehow())
```

### Docker / headless

Containers should **not** run a browser in the request path. Two patterns:

- **Sidecar service** — run the cookie service on a host with a browser and have
  apps fetch cookies over HTTP:
  ```bash
  python -m deepseek4free.browser.server --headless   # Linux + Xvfb
  curl "http://localhost:8000/cookies?url=https://chat.deepseek.com"
  ```
  Feed the result into `DEEPSEEK_COOKIES` or a callable provider.
- **Self-healing provider** — if a container *does* have a browser, use
  `deepseek4free.browser.refresh.RefreshingCookieProvider`, whose `refresh()` is
  invoked automatically when Cloudflare blocks a request.

## Error handling

```python
from deepseek4free import (
    DeepSeek, AuthenticationError, RateLimitError,
    NetworkError, CloudflareError, APIError,
)

try:
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": "Hi"}],
    )
except AuthenticationError:
    ...   # bad/expired token
except RateLimitError:
    ...   # back off
except CloudflareError:
    ...   # refresh cf_clearance cookie
except (NetworkError, APIError) as e:
    ...
```

## Project layout

```
src/deepseek4free/
├── client.py / async_client.py   # OpenAI-compatible sync & async clients
├── _session.py                   # native DeepSeek session ops
├── _transport.py / _async_transport.py  # curl_cffi HTTP, retries, CF handling
├── _messages.py                  # messages[] -> prompt flattening
├── _chunks.py                    # SSE parsing (thinking vs content)
├── _response.py / types.py       # OpenAI-shaped objects
├── config.py / cookies.py        # config + pluggable cookie providers
├── pow.py + wasm/                # proof-of-work solver
└── browser/                      # OPTIONAL [browser] extra: CF cookie capture
```

## Credits

Proof-of-work solver by @xtekky. Cloudflare bypass adapted from sarperavci's
CloudflareBypassForScraping.

## License

MIT — see [LICENSE](LICENSE).

# Neon Health Agent

WebSocket agent that solves the Neon Health `agent-puzzle` challenge chain end-to-end.

## What it does

Connects to the challenge WebSocket and responds to a randomized sequence of challenges:

- **Frequency routing** — identify as the AI co-pilot and reply with the matching digit.
- **Authorization** — transmit the vessel authorization code followed by `#`.
- **Inline math** — evaluate JS-style expressions (`+ - * / %`, parentheses, `Math.floor`) with a custom recursive-descent parser. Uses Python-style modulo so results are always non-negative (the `digits` format has no room for a minus sign).
- **Wikipedia lookups** — fetch `/api/rest_v1/page/summary/{title}` and return the N-th word of the extract.
- **Resume-grounded answers** — fetch the user's resume, strip HTML to text, and ask Claude Haiku 4.5 (via Amazon Bedrock) to answer questions within the required character range. Truncates at a word boundary if Haiku overshoots.
- **Transmission recall** — tracks everything we send so later *"Earlier you transmitted X. Speak the N-th word of that transmission"* challenges can recall a prior answer.

## Prerequisites

- Node.js 22+ (uses built-in `fetch`, `WebSocket`, `--env-file`, `--experimental-strip-types`)
- AWS credentials with Bedrock access to `us.anthropic.claude-haiku-4-5-20251001-v1:0` in `us-west-2`

## Setup

```bash
cp .env.example .env
# fill in NEON_CODE and RESUME_URL
npm install
```

## Run

```bash
npm start
```

Equivalently:

```bash
node --env-file=.env --experimental-strip-types connect.ts
```

The agent logs each incoming challenge, its reconstructed text, the dispatched handler, and the response. On a complete chain the server sends `{"type":"success"}` and closes.

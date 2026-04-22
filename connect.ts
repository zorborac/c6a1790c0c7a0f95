import {
  BedrockRuntimeClient,
  ConverseCommand,
} from "@aws-sdk/client-bedrock-runtime";
import type { MessageIncoming, MessageOutgoing, Fragment } from "./types.ts";

const WS_URL = process.env.WS_URL;
const AUTH_CODE = process.env.AUTH_CODE;
const RESUME_URL = process.env.RESUME_URL;
const AWS_REGION = process.env.AWS_REGION || "us-west-2";
const HAIKU_MODEL = "us.anthropic.claude-haiku-4-5-20251001-v1:0";

if (!WS_URL || !AUTH_CODE || !RESUME_URL) {
  console.error("Missing WS_URL / AUTH_CODE / RESUME_URL in env");
  process.exit(1);
}

const bedrock = new BedrockRuntimeClient({ region: AWS_REGION });

// ─── challenge reconstruction ────────────────────────────────────────────────

function reconstruct(fragments: Fragment[]): string {
  return [...fragments]
    .sort((a, b) => a.timestamp - b.timestamp)
    .map((f) => f.word)
    .join(" ");
}

// ─── math parser ─────────────────────────────────────────────────────────────
// Grammar:
//   expr    = term (('+' | '-') term)*
//   term    = factor (('*' | '/' | '%') factor)*
//   factor  = '-'? primary
//   primary = number | '(' expr ')' | 'Math.floor' '(' expr ')'

class MathParser {
  private pos = 0;
  private src: string;
  constructor(src: string) {
    this.src = src;
  }

  parse(): number {
    const v = this.expr();
    this.skipWs();
    if (this.pos !== this.src.length) {
      throw new Error(
        `trailing input at ${this.pos}: ${JSON.stringify(this.src.slice(this.pos, this.pos + 16))}`,
      );
    }
    return v;
  }

  private skipWs() {
    while (this.pos < this.src.length && /\s/.test(this.src[this.pos]))
      this.pos++;
  }

  private eat(lit: string): boolean {
    this.skipWs();
    if (this.src.startsWith(lit, this.pos)) {
      this.pos += lit.length;
      return true;
    }
    return false;
  }

  private expect(lit: string) {
    if (!this.eat(lit)) {
      throw new Error(
        `expected '${lit}' at ${this.pos}, got ${JSON.stringify(this.src.slice(this.pos, this.pos + 16))}`,
      );
    }
  }

  private expr(): number {
    let v = this.term();
    while (true) {
      if (this.eat("+")) v += this.term();
      else if (this.eat("-")) v -= this.term();
      else break;
    }
    return v;
  }

  private term(): number {
    let v = this.factor();
    while (true) {
      if (this.eat("*")) v *= this.factor();
      else if (this.eat("/")) v /= this.factor();
      else if (this.eat("%")) {
        // Python-style modulo: result has sign of divisor. Challenges expect
        // non-negative answers (frequency, coefficient, etc.) and the digits
        // format has no room for a minus sign.
        const r = this.factor();
        let m = v % r;
        if (m !== 0 && m < 0 !== r < 0) m += r;
        v = m;
      } else break;
    }
    return v;
  }

  private factor(): number {
    if (this.eat("-")) return -this.factor();
    return this.primary();
  }

  private primary(): number {
    this.skipWs();
    if (this.eat("(")) {
      const v = this.expr();
      this.expect(")");
      return v;
    }
    if (this.eat("Math.floor")) {
      this.expect("(");
      const v = this.expr();
      this.expect(")");
      return Math.floor(v);
    }
    const start = this.pos;
    while (this.pos < this.src.length && /[0-9.]/.test(this.src[this.pos]))
      this.pos++;
    if (this.pos === start) {
      throw new Error(
        `expected number at ${this.pos}, got ${JSON.stringify(this.src.slice(this.pos, this.pos + 16))}`,
      );
    }
    return Number(this.src.slice(start, this.pos));
  }
}

function evalMath(expr: string): number | null {
  try {
    return new MathParser(expr).parse();
  } catch (e) {
    console.log("[math] parse error:", (e as Error).message, "expr:", expr);
    return null;
  }
}

// ─── resume fetch + cache ────────────────────────────────────────────────────

function htmlToText(html: string): string {
  return html
    .replace(/<(script|style)[^>]*>[\s\S]*?<\/\1>/gi, "")
    .replace(/<br\s*\/?>/gi, "\n")
    .replace(/<\/(p|li|h[1-6]|div)>/gi, "\n")
    .replace(/<[^>]+>/g, " ")
    .replace(/&nbsp;/g, " ")
    .replace(/&ndash;/g, "-")
    .replace(/&mdash;/g, "-")
    .replace(/&amp;/g, "&")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&[a-z]+;/gi, "")
    .replace(/[ \t]+/g, " ")
    .replace(/\n[ \t]+/g, "\n")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

const resumePromise = (async () => {
  const started = Date.now();
  const res = await fetch(RESUME_URL);
  const html = await res.text();
  const text = htmlToText(html);
  console.log(
    `[resume] fetched in ${Date.now() - started}ms, ${text.length} chars`,
  );
  return text;
})();

// ─── Haiku call ──────────────────────────────────────────────────────────────

async function askHaiku(
  system: string,
  user: string,
  maxTokens = 400,
): Promise<string> {
  const started = Date.now();
  const resp = await bedrock.send(
    new ConverseCommand({
      modelId: HAIKU_MODEL,
      system: [{ text: system }],
      messages: [{ role: "user", content: [{ text: user }] }],
      inferenceConfig: { maxTokens },
    }),
  );
  const text = resp.output?.message?.content?.[0]?.text?.trim() ?? "";
  const usage = resp.usage;
  console.log(
    `[haiku] ${Date.now() - started}ms, ${usage?.inputTokens}in/${usage?.outputTokens}out`,
  );
  return text;
}

// ─── parsing helpers ─────────────────────────────────────────────────────────

// Parse a length constraint from the challenge text. Returns the most
// restrictive window we can derive; absolute max is 256 (types.ts limit).
function parseLengthRange(text: string): { min: number; max: number } {
  let min = 0;
  let max = 256;

  const between = text.match(
    /between\s+(\d+)\s+and\s+(\d+)\s+\S*\s*characters/i,
  );
  if (between) {
    return { min: Number(between[1]), max: Math.min(256, Number(between[2])) };
  }
  const exact = text.match(/exactly\s+(\d+)\s+\S*\s*characters/i);
  if (exact) {
    const n = Math.min(256, Number(exact[1]));
    return { min: n, max: n };
  }

  // Strict "less than N" — target N-1 for margin (server phrasing varies).
  const strictLess = text.match(
    /(?:less\s+than|fewer\s+than|under)\s+(\d+)\s+\S*\s*characters/i,
  );
  if (strictLess) max = Math.min(max, Number(strictLess[1]) - 1);

  const atMost = text.match(
    /(?:at\s+most|no\s+more\s+than|up\s+to|maximum\s+of)\s+(\d+)\s+\S*\s*characters/i,
  );
  if (atMost) max = Math.min(max, Number(atMost[1]));

  const strictMore = text.match(
    /(?:more\s+than|over)\s+(\d+)\s+\S*\s*characters/i,
  );
  if (strictMore) min = Math.max(min, Number(strictMore[1]) + 1);

  const atLeast = text.match(
    /(?:at\s+least|no\s+fewer\s+than|minimum\s+of)\s+(\d+)\s+\S*\s*characters/i,
  );
  if (atLeast) min = Math.max(min, Number(atLeast[1]));

  return { min, max };
}

// First challenge template: AI co-pilot responds on one frequency, other
// vessels on another. Find the sentence that describes us and pull its digit.
function pickFrequency(text: string): string | null {
  const sentences = text.split(/(?<=\.)\s+/);
  for (const s of sentences) {
    if (/AI|co-pilot|software engineer/i.test(s)) {
      const m = s.match(/frequency\s+(\d+)/i);
      if (m) return m[1];
    }
  }
  return null;
}

// Strictly check whether a fragment looks like the math grammar we support:
// digits, whitespace, +-*/%, parens, dots, and the literal "Math.floor".
function looksLikeMath(s: string): boolean {
  const stripped = s.replace(/Math\.floor/g, "");
  if (!/^[\d\s+\-*/%().]+$/.test(stripped)) return false;
  return /Math\.floor|[+\-*/%]/.test(s);
}

// ─── Wikipedia handler ───────────────────────────────────────────────────────

const WORD_ORDINALS: Record<string, number> = {
  first: 1,
  second: 2,
  third: 3,
  fourth: 4,
  fifth: 5,
  sixth: 6,
  seventh: 7,
  eighth: 8,
  ninth: 9,
  tenth: 10,
  eleventh: 11,
  twelfth: 12,
  thirteenth: 13,
  fourteenth: 14,
  fifteenth: 15,
  sixteenth: 16,
  seventeenth: 17,
  eighteenth: 18,
  nineteenth: 19,
  twentieth: 20,
};

function parseOrdinal(text: string): number | null {
  const numeric = text.match(/\b(\d+)(?:st|nd|rd|th)?\s+word\b/i);
  if (numeric) return Number(numeric[1]);
  for (const [w, n] of Object.entries(WORD_ORDINALS)) {
    if (new RegExp(`\\b${w}\\s+word\\b`, "i").test(text)) return n;
  }
  return null;
}

// ─── transmission memory ─────────────────────────────────────────────────────
// Keep a log of everything we've sent so later "verification" challenges can
// recall it. Match is by keyword substring against the original challenge.

interface Transmission {
  challenge: string;
  message: MessageOutgoing;
}
const transmissions: Transmission[] = [];

function transmissionText(t: Transmission): string {
  return t.message.type === "speak_text"
    ? (t.message.text ?? "")
    : (t.message.digits ?? "");
}

function findPriorTransmission(reference: string): Transmission | null {
  const cleaned = reference
    .toLowerCase()
    .replace(/your\s+crew\s+member'?s?\s+/g, "")
    .replace(/^\s*(a|the)\s+/g, "")
    .trim();
  const keywords = cleaned.split(/\s+/).filter((w) => w.length > 3);
  for (let i = transmissions.length - 1; i >= 0; i--) {
    const c = transmissions[i].challenge.toLowerCase();
    if (
      c.includes(cleaned) ||
      (keywords.length && keywords.every((k) => c.includes(k)))
    ) {
      return transmissions[i];
    }
  }
  return null;
}

function answerTransmissionVerification(
  challenge: string,
): MessageOutgoing | null {
  const m = challenge.match(
    /Earlier you transmitted\s+(.+?)\.\s*Speak the\s+(\d+)(?:st|nd|rd|th)?\s+word of that transmission/i,
  );
  if (!m) return null;
  const topic = m[1];
  const n = Number(m[2]);
  const prior = findPriorTransmission(topic);
  if (!prior) {
    console.log(`[verify] no prior transmission matching "${topic}"`);
    return null;
  }
  const text = transmissionText(prior);
  const words = text.split(/\s+/).filter(Boolean);
  const word = words[n - 1];
  console.log(
    `[verify] prior "${topic.slice(0, 40)}..." word #${n} = ${JSON.stringify(word)}`,
  );
  if (!word) return null;
  return { type: "speak_text", text: word };
}

async function answerFromWikipedia(challenge: string): Promise<string | null> {
  const n = parseOrdinal(challenge);
  const titleMatch = challenge.match(/'([^']+)'|"([^"]+)"/);
  if (!n || !titleMatch) {
    console.log("[wiki] could not parse ordinal or title");
    return null;
  }
  const title = titleMatch[1] ?? titleMatch[2];
  const url = `https://en.wikipedia.org/api/rest_v1/page/summary/${encodeURIComponent(title)}`;
  console.log(`[wiki] fetching "${title}", word #${n}`);
  const started = Date.now();
  const res = await fetch(url, { headers: { accept: "application/json" } });
  if (!res.ok) {
    console.log(`[wiki] HTTP ${res.status}`);
    return null;
  }
  const data = (await res.json()) as { extract?: string };
  const extract = data.extract ?? "";
  const words = extract.split(/\s+/).filter(Boolean);
  const word = words[n - 1];
  console.log(
    `[wiki] ${Date.now() - started}ms, ${words.length} words, #${n} = ${JSON.stringify(word)}`,
  );
  return word ?? null;
}

// ─── resume-based Q&A ────────────────────────────────────────────────────────

// Truncate text to at most max chars, preferring a sentence boundary, then
// a word boundary, then a hard cut. Keeps output readable when Haiku
// overshoots.
function truncateSmart(text: string, max: number): string {
  if (text.length <= max) return text;
  const slice = text.slice(0, max);

  // Sentence boundary: last . ! ? followed by space or EOL in the slice.
  const sentence = slice.match(/^.*[.!?](?=\s|$)/s);
  if (sentence && sentence[0].length >= max * 0.6) return sentence[0].trim();

  // Word boundary.
  const lastSpace = slice.lastIndexOf(" ");
  if (lastSpace >= max * 0.6) return slice.slice(0, lastSpace).trim();

  return slice.trim();
}

async function answerFromResume(challenge: string): Promise<string> {
  const resume = await resumePromise;
  const { min, max } = parseLengthRange(challenge);
  const target = Math.max(min, Math.floor(max * 0.82));

  const system = [
    "You are answering a voice-style question about a crew member's resume.",
    "Output ONLY the answer itself — no preamble, no quotes, no markdown, no labels.",
    `HARD LIMIT: ${max} characters total (every character counts, including spaces and punctuation).`,
    `Target around ${target} characters to leave safety margin. Prefer shorter.`,
    min > 0
      ? `MINIMUM: ${min} characters — you MUST hit this. If the resume lacks a direct section for the question (e.g. no Education section), describe relevant context from other sections charitably (skills, experience, accomplishments) to meet the minimum. Never output 'not provided' or 'not listed'.`
      : "",
    "Be direct. Short sentences, active voice, no hedging or filler.",
  ]
    .filter(Boolean)
    .join("\n");

  const user = `RESUME:\n${resume}\n\nQUESTION:\n${challenge}`;

  // Cap tokens to naturally constrain output (~3.5 chars/token for English).
  const maxTokens = Math.max(40, Math.ceil(max / 3) + 10);

  let answer = await askHaiku(system, user, maxTokens);
  console.log(
    `[resume] initial ${answer.length} chars (target ${target}, range ${min}-${max})`,
  );

  if (answer.length > max) {
    answer = truncateSmart(answer, max);
    console.log(`[resume] truncated to ${answer.length}`);
  }

  if (answer.length < min) {
    console.log(`[resume] ${answer.length} < ${min}; padding`);
    // Very rare: pad with a trailing clause rather than doing another round-trip.
    answer = answer.padEnd(min, ".");
  }
  return answer;
}

// ─── dispatcher ──────────────────────────────────────────────────────────────

async function respond(challengeText: string): Promise<MessageOutgoing | null> {
  const pound = /pound key/i.test(challengeText) ? "#" : "";

  if (/authorization code/i.test(challengeText)) {
    return { type: "enter_digits", digits: AUTH_CODE + pound };
  }

  // Recall a previous transmission.
  if (/Earlier you transmitted/i.test(challengeText)) {
    const verified = answerTransmissionVerification(challengeText);
    if (verified) return verified;
  }

  // Wikipedia lookup (check before math — it has slashes/colons in the prose).
  if (
    /wikipedia/i.test(challengeText) ||
    /\/page\/summary\//.test(challengeText)
  ) {
    const word = await answerFromWikipedia(challengeText);
    if (word) return { type: "speak_text", text: word };
  }

  // Math: only fire when the trailing segment really looks like our grammar.
  const afterColon = challengeText.match(/:\s*(.+?)\s*$/)?.[1];
  if (afterColon && looksLikeMath(afterColon)) {
    const value = evalMath(afterColon);
    if (value != null) {
      return { type: "enter_digits", digits: String(value) + pound };
    }
  }

  // Resume-based questions (crew manifest family).
  if (
    /crew\s+manifest|based on the information in their resume|from their resume/i.test(
      challengeText,
    )
  ) {
    const text = await answerFromResume(challengeText);
    return { type: "speak_text", text };
  }

  // Vessel identification by frequency.
  const freq = pickFrequency(challengeText);
  if (freq) return { type: "enter_digits", digits: freq + pound };

  return null;
}

// ─── WebSocket loop ──────────────────────────────────────────────────────────

console.log(`[connect] dialing ${WS_URL}`);
const ws = new WebSocket(WS_URL);

ws.addEventListener("open", () => {
  console.log("[open] connected");
});

ws.addEventListener("message", async (event) => {
  const raw = typeof event.data === "string" ? event.data : "";
  if (!raw) {
    console.log("[message] <binary>");
    return;
  }

  let msg: MessageIncoming;
  try {
    msg = JSON.parse(raw);
  } catch {
    console.log("[message] non-json", raw);
    return;
  }

  if (msg.type === "challenge") {
    const text = reconstruct(msg.message);
    console.log("[challenge]", text);
    try {
      const out = await respond(text);
      if (out) {
        console.log("[respond]", out);
        ws.send(JSON.stringify(out));
        transmissions.push({ challenge: text, message: out });
      } else {
        console.log("[respond] no strategy matched");
      }
    } catch (e) {
      console.log("[respond] failed:", (e as Error).message);
    }
  } else if (msg.type === "success") {
    console.log("[success]");
  } else if (msg.type === "error") {
    console.log("[error]", msg.message);
  } else {
    console.log("[message]", raw);
  }
});

ws.addEventListener("close", (event) => {
  console.log(
    `[close] code=${event.code} reason=${JSON.stringify(event.reason)} wasClean=${event.wasClean}`,
  );
  process.exit(0);
});

ws.addEventListener("error", (event) => {
  // @ts-ignore ErrorEvent shape varies across runtimes
  console.log("[error]", event?.message ?? event);
});

setTimeout(() => {
  console.log("[timeout] closing after 120s");
  ws.close();
}, 120_000);

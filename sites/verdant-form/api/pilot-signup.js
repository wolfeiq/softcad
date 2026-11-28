// Vercel Function, served at /api/pilot-signup.
// Stores each research-pilot sign-up as a contact in Resend. No email is sent.
// Env vars (Vercel > Project > Settings > Environment Variables):
//   RESEND_API_KEY     required  Resend API key (re_...)
//   RESEND_SEGMENT_ID  optional  segment to add every sign-up to

const RESEND = 'https://api.resend.com';
const EMAIL_RE = /^[^\s@<>"]+@[^\s@<>"]+\.[^\s@<>"]{2,}$/;

// Best-effort rate limit per warm function instance: 5 requests / 10 min / IP.
const hits = new Map();
function rateLimited(ip) {
  const now = Date.now(), windowMs = 10 * 60 * 1000;
  const recent = (hits.get(ip) || []).filter(t => now - t < windowMs);
  recent.push(now);
  hits.set(ip, recent);
  return recent.length > 5;
}

const clean = (v, max) => String(v ?? '').replace(/[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F]/g, '').trim().slice(0, max);
const redirect = (path) => new Response(null, { status: 303, headers: { Location: path } });

async function createContact(body, key) {
  const res = await fetch(`${RESEND}/contacts`, {
    method: 'POST',
    headers: { Authorization: `Bearer ${key}`, 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  return { ok: res.ok, status: res.status, text: res.ok ? '' : await res.text() };
}

export async function POST(req) {
  const { RESEND_API_KEY: key, RESEND_SEGMENT_ID: segment } = process.env;
  if (!key) { console.error('missing RESEND_API_KEY'); return redirect('/?signup=error#pilot'); }

  let form;
  try { form = await req.formData(); } catch { return redirect('/?signup=error#pilot'); }

  // Honeypot: bots fill the hidden field. Pretend success, store nothing.
  if (clean(form.get('extra-field'), 100)) return redirect('/?signup=success#pilot');

  const ip = (req.headers.get('x-forwarded-for') || '').split(',')[0].trim() || req.headers.get('x-real-ip') || 'unknown';
  if (rateLimited(ip)) return redirect('/?signup=limit#pilot');

  const email = clean(form.get('email'), 320).toLowerCase();
  if (!EMAIL_RE.test(email)) return redirect('/?signup=invalid#pilot');

  const base = { email };
  if (segment) base.segments = [{ id: segment }];

  try {
    const r = await createContact(base, key);
    // 409 / "already exists": the person signed up before; treat as success.
    if (!r.ok && !(r.status === 409 || /exist/i.test(r.text))) throw new Error(`resend /contacts ${r.status}: ${r.text}`);
  } catch (err) {
    console.error(err.message);
    return redirect('/?signup=error#pilot');
  }
  return redirect('/?signup=success#pilot');
}

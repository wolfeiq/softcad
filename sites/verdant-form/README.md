# Softcad research-pilot landing page

This static landing page lives in `dist/`. It presents Softcad's proposed calibrated design–build–test loop and invites researchers to join a pilot. The page is separate from the Softcad workbench at `http://127.0.0.1:5173/`.

The current page has a scroll-responsive mint crystal over a moss floor, three short research-problem statements, a seven-step product timeline labelled **today**, **in development**, or **vision**, a screenshot of the current arm workspace, and a research-pilot form. The timeline and product copy describe intended capabilities; they are not evidence of physical validation. See the repository's [`docs/V1_SCOPE.md`](../../docs/V1_SCOPE.md) for the current arm scope and [`PRODUCT.md`](../../PRODUCT.md) for the broader vision.

## Local preview

From this directory, run `./start_preview.ps1` and open `http://127.0.0.1:4173/`. The script serves `dist/` on localhost. The pilot form does not submit from this local preview.

## Publishing and pilot form

The site is hosted on Vercel. `vercel.json` publishes `dist/` as static files, and `api/pilot-signup.js` runs as a Vercel Function at `/api/pilot-signup`. The function validates the form, filters spam with a honeypot, rate-limits per IP, and saves each email address as a contact in [Resend](https://resend.com). No email is sent.

Deploy from this folder: connect it to a Vercel project through Git, or run `npx vercel --prod`. In Vercel (Project → Settings → Environment Variables) set:

- `RESEND_API_KEY` (required)
- `RESEND_SEGMENT_ID` (optional): a segment to add every sign-up to

Not yet verified end to end on a live deploy.

## Numerical example

To rebuild the included numerical example from the repository environment, run:

```powershell
.\.venv\Scripts\python.exe -m scripts.arm_pilot sites\verdant-form\dist\example-output
```

The generated results compare numerical models. Physical accuracy, tooling fit, controller tracking, and fewer-builds-to-spec are open pilot questions; see [`docs/V1_SCOPE.md`](../../docs/V1_SCOPE.md).

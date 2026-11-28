# Softcad research-pilot landing page

This static landing page lives in `dist/`. It presents Softcad's proposed calibrated design–build–test loop and invites researchers to join a pilot. The page is separate from the Softcad workbench at `http://127.0.0.1:5173/`.

The current page has a scroll-responsive mint crystal over a moss floor, three short research-problem statements, a seven-step product timeline labelled **today**, **in development**, or **vision**, a screenshot of the current arm workspace, and a research-pilot form. The timeline and product copy describe intended capabilities; they are not evidence of physical validation. See the repository's [`docs/V1_SCOPE.md`](../../docs/V1_SCOPE.md) for the current arm scope and [`PRODUCT.md`](../../PRODUCT.md) for the broader vision.

## Local preview

From this directory, run `./start_preview.ps1` and open `http://127.0.0.1:4173/`. The script serves `dist/` on localhost. The pilot form does not submit from this local preview.

## Publishing and pilot form

Treat `dist/` as the current site source when preparing a deployment. The form uses [Netlify Forms](https://docs.netlify.com/manage/forms/setup/) with a honeypot and a thank-you page. After deploying to a Netlify site, enable form detection and verify that `research-pilot` appears in the Netlify dashboard. The form collects an email address, team or lab, project description, and the step that takes the most effort. No Netlify site is connected to this checkout, so submission has not been verified end to end.

**Font licensing:** The local `dist/assets/perandory-*.otf` files are preview fonts marked **Personal Use Only**. They are for local design testing and must not be committed or published with this site. Supply a properly licensed webfont before deployment for the exact typography. Without it, the CSS falls back to Georgia. See `dist/FONT_PREVIEW_LICENSE.txt` and `dist/assets/perandory-preview-license.txt`.

## Numerical example

To rebuild the included numerical example from the repository environment, run:

```powershell
.\.venv\Scripts\python.exe -m scripts.arm_pilot sites\verdant-form\dist\example-output
```

The generated results compare numerical models. Physical accuracy, tooling fit, controller tracking, and fewer-builds-to-spec are open pilot questions; see [`docs/V1_SCOPE.md`](../../docs/V1_SCOPE.md).

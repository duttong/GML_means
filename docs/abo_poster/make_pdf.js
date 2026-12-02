// Render poster.html to a print-ready 36 x 24 in PDF and a 2x PNG.
// Needs Node with Playwright and internet access for Google Fonts.
//   python3 docs/abo_poster/build_poster.py && node docs/abo_poster/make_pdf.js
const path = require('path');
const { chromium } = require('playwright');

(async () => {
  const dir = __dirname;
  const out = path.join(dir, 'ABO_ODS_trends_poster_36x24');
  const scale = Number(process.env.SCALE || 2);
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 3456, height: 2304 }, deviceScaleFactor: scale });
  await page.goto('file://' + path.join(dir, 'poster.html'));
  await page.evaluate(() => document.fonts.ready);
  await page.waitForTimeout(800);
  await page.screenshot({ path: (process.env.OUT || out) + '.png' });
  if (!process.env.OUT) {
    await page.pdf({ path: out + '.pdf', width: '36in', height: '24in', printBackground: true,
      margin: { top: 0, right: 0, bottom: 0, left: 0 }, pageRanges: '1' });
  }
  await browser.close();
  console.log('Wrote ' + (process.env.OUT || out));
})();

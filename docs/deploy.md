# Putting the results site on bandits.peterparker.ca

The site is three pages in `web/` (`index.html`, the short version for any reader;
`details.html`, the full results; `architecture.html`, how it is built), with no backend, so hosting it is a file upload and one DNS
record. `.github/workflows/site.yml` builds it with `tools/site.py` (the portfolio's shared
site builder; the copy differs only in writing its typographic characters as escapes), checks it, and uploads it on every push to `main` that
changes the pages, their numbers or the diagrams.

Every number on the pages comes from `results/site-values.json` and `web/data.json`, which
`fairshare report` writes from the committed results. To build and check the site locally:

```
python tools/site.py build --web web --values results/site-values.json --docs docs --out dist
python tools/site.py check dist
```

## 1. The app (done 2026-12-25)

`bandits-peterparker-ca` in resource group `rg-portfolio-2`, East US 2, served at
`red-pebble-03143480f.8.azurestaticapps.net`. It is on the Free plan, CA$0.

```powershell
az staticwebapp create --name bandits-peterparker-ca --resource-group rg-portfolio-2 `
  --location eastus2 --sku Free --subscription "PAP-POCs 2"
```

It has no deployment source, so Azure commits no workflow here; this repository's own
workflow does the upload.

## 2. The deploy token and the switch (done 2026-12-25)

The token goes from the Azure CLI straight into GitHub's secret store, never on screen or in
a file. **The token alone is enough to publish to the site.**

```powershell
az staticwebapp secrets list --name bandits-peterparker-ca --resource-group rg-portfolio-2 `
  --subscription "PAP-POCs 2" --query properties.apiKey -o tsv |
  gh secret set AZURE_STATIC_WEB_APPS_API_TOKEN --repo Peter-A-P/contextual-bandits

gh variable set SITE --body on --repo Peter-A-P/contextual-bandits
```

While `SITE` is anything but `on`, the workflow skips. To publish without a change:
`gh workflow run site.yml --repo Peter-A-P/contextual-bandits`.

## 3. The DNS record, at Cloudflare (by hand, done 2026-12-29)

In the Cloudflare dashboard, `peterparker.ca`, **DNS**, **Records**, **Add record**:

| Type | Name | Target | Proxy status | TTL |
|---|---|---|---|---|
| CNAME | `bandits` | `red-pebble-03143480f.8.azurestaticapps.net` | **DNS only** | Auto |

It must be **DNS only** (the grey cloud): a proxied record hides the target, so Azure cannot
validate it or issue the certificate. Then:

```powershell
az staticwebapp hostname set --name bandits-peterparker-ca --resource-group rg-portfolio-2 `
  --hostname bandits.peterparker.ca --subscription "PAP-POCs 2"
```

Azure issues and renews the certificate itself. Right after the address was added, some of its
servers still sent the default certificate, so requests failed on and off until the new one
had reached them all.

## 4. Check it

- `https://bandits.peterparker.ca` serves over HTTPS with no certificate warning.
- The browser console is empty on both pages: a content security policy violation shows there
  and nowhere else.
- The figures match the README.

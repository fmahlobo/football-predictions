# Betway feed discovery (Phase A) — go/no-go report

Date: 2026-12-09 (session). Environment: sandbox egress (non-ZA IP apparent).

## What the frontend actually does

`https://www.betway.co.za/sport/soccer` is a Nuxt SPA shell (5 KB, no data).
Runtime config is embedded in the shell (`window.__NUXT__.config.public`):

- `sportsDomain` (new bookmaker, ZA enabled): `https://feeds-{cluster}2.betwayafrica.com/br/_apis/sport`
- `sportsDomainRadar` (legacy): `/sportsapi/br` on www.betway.co.za
- `signalrSports`: `https://feeds-{cluster}2.betwayafrica.com/br/_apis/public-hub`
- `signalrSportsRadar`: `/synapse-hub/br` (www.betway.co.za)
- `graphqlUrl`: `https://kipem.betway.co.tz/graphql` (runtime config)
- `newBookmakerEnabled` includes `ZA`.

## Verified working (unauthenticated)

- SignalR negotiate: `POST https://www.betway.co.za/synapse-hub/br/synapse-hub/negotiate?negotiateVersion=1`
  → 200 with `connectionId`/`connectionToken`, WebSockets + LongPolling available.
- BetBook REST listing (both bases):
  `GET https://www.betway.co.za/sportsapi/br/v1/BetBook/{Highlights|Upcoming}/?countryCode=ZA&sportId=soccer&Skip=0&Take=20&cultureCode=en&isEsport=false&boostedOnly=false&marketTypes=...`
  and `https://feeds-za2.betwayafrica.com/br/_apis/sport/v1/BetBook/...`
  → 200 JSON `{events, markets, outcomes, prices, scores, ...}$.
  Validates inputs (`Sport Soccer does not exist` for wrong case;
  `Market types cannot be null or empty` when omitted). No auth header needed.

## The blocker

1. **Valid `marketTypes` names are required** and come from the sports-config
   endpoint `GET /cron/sports/{brand=country}/{locale}` (config client,
   `https://config.betwayafrica.com/cron/sports/ZA/<locale>`), whose response
   carries `sports[].filterMarkets[].name` / `defaultMarkets`.
2. From this egress IP that endpoint returns **204 empty** for every locale
   tried (`en`, `en-ZA`, `en_ZA`, `en-GB`) — consistent with geo-gating
   (the config service only serves the ZA catalogue to ZA egress).
3. Every guessed market name (`Win/Draw/Win`, `1X2`, `3Way`, `Match Odds`,
   `FullTimeResult`, … 20+ candidates) returns an empty event list, also
   consistent with a geo-filtered catalogue.
4. Hub subscription methods were identified in the bundles
   (`SubscribeToBetBookEventUpdates`, `UnSubscribeToBetBookEventUpdates`,
   listener endpoints `event/market/outcome/price/score/producer`;
   subscribe payload `{eventIds, marketTypes, countryCode}`), but
   subscription presupposes eventIds from the REST listing — chicken-and-egg
   while the listing/config are geo-gated here.

## Verdict

**No-go from this environment.** Not an auth wall (negotiate + REST are
unauthenticated), but a geo/catalogue wall: the ZA feed does not serve its
catalogue to this egress IP. Circumventing geo restrictions (e.g. spoofed
forwarding headers) was not attempted.

## Options to revisit

1. **Manual odds columns** in `fixtures.csv` (copy Betway prices for selected
   fixtures) — works today, no scraping.
2. **FootyStats API** (£29.99/mo Hobby): licensed programmatic odds
   (`odds_ft_1/x/2`) for all leagues, designed for prediction use.
3. **Browser capture from a ZA session**: user exports sample BetBook JSON
   responses (DevTools → Network) from their own Betway session; parser +
   integration can then be built against real payloads, still subject to
   feed fragility and Betway T&Cs on automated collection.

A row of `spectral-instanton rate` or `scan` that recommends no rate is `uncertain`. It was `ok` with its numerical error alone, although nothing had measured how far the formula is from the exact rate. On an Eckart barrier at half its crossover temperature it gave 8.161 with an error of 0.00007, against the exact 8.365. No rate and no error changes.

Two settings give such rows, and a run with one of them now ends with exit status 3. With `uniform = false`, set `uniform = true` to get the whole error and `ok` rows back. With `route = "uniform"` and no `uniform` key, set `route = "chirped"`. A script that needs the numerical part only reads `stopping_bar.target_met` and `stopping_bar.total` in place of `status` and the exit status.

The text report of the `orbit` command says that its error is that of the calculation only.

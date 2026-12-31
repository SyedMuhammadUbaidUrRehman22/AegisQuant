# Execution Engine

Stage 8 turns an accepted portfolio into orders and fills them in a simulated account that starts
with $1,000,000. When trading is halted, it blocks new trades and keeps what is held. There is no
real broker and no real money.

## A normal day

First bring prices, features and regimes up to date (Stages 1 to 3). Then, every day:

```bash
python -m execution_engine settle --as-of 2026-09-08T21:00:00Z
python -m risk_engine monitor --as-of 2026-09-08T21:00:00Z
```

On a day with a new portfolio, go on with these. The settings assume one every 21 sessions.

```bash
python -m portfolio_optimization --as-of 2026-09-08T21:00:00Z
python -m risk_engine check --as-of 2026-09-08T21:00:00Z
python -m execution_engine submit --as-of 2026-09-08T21:00:00Z
```

The orders trade from the next session on, so the next `settle` shows the first fills. On the very
first day there is no account yet: start with `portfolio_optimization`, and `submit` opens it.

## The commands

| Command | Run it | What it does | Exit code 1 |
| --- | --- | --- | --- |
| `submit` | after `check` accepted a portfolio | sends its orders; the first time it also opens the account | nothing was sent |
| `settle` | every day, once the new prices are stored | fills open orders, pays dividends, values the account, compares the books and follows the kill switch | trading is not active, or it stopped early |
| `status` | at any time | shows the trading state, the account, open orders and a running liquidation; changes nothing | trading is not active, or the account was never opened |
| `halt` | when you want trading to stop | halts trading and cancels the orders that may no longer trade | it did not finish; look at `status` |
| `reduce` | when one position is too large | sells the shares that you name, also while trading is halted | nothing was sent |
| `liquidate` | in an emergency | halts trading and sells what is held | nothing is sold, but trading can be halted already; look at `status` |

`submit`, `settle`, `reduce` and `liquidate` need `--as-of`. The other two always work on the last
settled close. These need a person:

```bash
python -m execution_engine status
python -m execution_engine halt --person "A. Person" --reason "Prices look wrong"
python -m execution_engine reduce --as-of 2026-09-08T21:00:00Z --symbol SPY --quantity 100 \
  --person "A. Person" --reason "Too much in SPY" --confirm "REDUCE RISK"
python -m execution_engine liquidate --as-of 2026-09-08T21:00:00Z \
  --person "A. Person" --reason "Prices are wrong" --confirm "LIQUIDATE EVERYTHING"
```

Each command prints a line of JSON. A refusal is printed as `refused` with its reason. Any other
error prints no JSON and is exit code 1 too. A missing or misspelled option is exit code 2.

- **Several days at once:** `settle` works through every session since the last one, in order. It
  checks the kill switch after each close, before the next session can fill anything.
- **What it cost:** `settle` logs the slippage of each order that traded, in hundredths of a
  percent: `cost_bps` is spread and impact, `market_move_bps` is what the price did meanwhile.
- **`reduce` while trading is active** is refused as long as orders of a portfolio are open. Wait
  until they are filled, or halt trading, which cancels them. The same person cannot send the same
  sale for the same reason twice on one day.
- **A refused first `submit`** can still have opened the account, with cash only. From then on run
  `settle` every day, as usual.
- **The name** is stored for good, but nothing proves it until there are logins (Stage 10).

## The three trading states

| State | What can trade | What you can do |
| --- | --- | --- |
| `active` | accepted portfolios, and sales with `reduce` | everything except a recovery |
| `halted` | only sales with `reduce` | `reduce`, `liquidate`, or the recovery with `python -m risk_engine reset` |
| `liquidating` | only the sales of the liquidation | wait for its end, or stop it with `halt` |

- **Active** starts when the account is opened. After a halt, only a recovery leads back to it.
- **Halted** starts after a trip of the kill switch, after `halt`, or when the books differ. Open
  orders of a portfolio are cancelled. Shares that were already bought stay.
- **Liquidating** starts only with `liquidate`. It always ends in `halted`, whether it worked or
  not.

`settle` and `monitor` work in every state. Keep running them every day, because the account goes on
gaining and losing value.

## After the kill switch tripped

It trips when the account closes more than 15% below its peak. `settle` then shows `halted` with the
cause `kill_switch` and returns 1. Nothing was sold.

1. **Look.** `python -m risk_engine monitor` shows the drawdown and the open trips. `status` shows
   what is held and which orders are still open.
2. **Choose** one of three. You can change your mind later.
   - **Wait:** do nothing and keep the positions. The account can recover, or lose more.
   - **Reduce:** sell some shares with `reduce`, one ETF at a time. It is refused if other open
     sales already offer these shares, or if it could raise the one-day VaR or CVaR in dollars.
     That can happen with an ETF that offsets others, such as a bond fund.
   - **Liquidate:** sell everything with `liquidate`. See
     [emergency liquidation](../docs/stage_8_liquidation.md) for the steps and for what to do if it
     fails.
3. **Go on every day** with `settle` and `monitor`. The sales trade from the next session on.
4. **Recover** once the cause is gone. Use the last settled close as the date:

   ```bash
   python -m risk_engine reset --as-of 2026-09-18T21:00:00Z --person "A. Person" \
     --reason "Drawdown is back at 12%" --confirm "RESUME TRADING"
   ```

   It needs all of these:
   - The drawdown is back at 15% or below, or the one-day VaR of the account is at most 1.25%.
   - What is held is within all other limits of the [risk engine](../risk_engine/README.md).
   - Our books match the broker's.
   - No liquidation is running.

   If one is not met, it changes nothing, lists every condition and returns 1. For example, if one
   ETF has grown to 26% of the account, sell a little of it with `reduce` and try again. Do not wait
   for it to shrink by itself: in the evaluation, that took three and a half years.
5. **Trade again** with a new portfolio at the next close. One from the day of the recovery or
   before is not bought.

After `halt`, steps 3 to 5 are the same, only the first condition does not apply.

## What the simulation assumes

- **Prices within a day** are not known. The price is assumed to move in a straight line from the
  open to the close.
- **Volume within a day** follows an assumed curve over 13 half hours: 13% in the first, 18% in the
  last, and least at midday. An order is split in the same way (`vwap`). If the usual volume of an
  ETF is not known, its order is split into equal parts (`twap`).
- **Size:** all orders in one ETF together take at most 10% of the volume of a half hour, and 20% in
  a liquidation. What is left waits for the next session. The next portfolio cancels it.
- **Costs:** half the spread (0.02% of the price), plus an impact that grows with the order's share
  of the volume and with the volatility. These numbers are assumptions, not measurements.
- **Dividends** are paid in cash on the ex-date for the shares held at the close before. The cash
  waits for the next portfolio.
- **Share splits:** the source then restates all earlier prices. `settle` finds that when it settles
  the first session after the split. It converts the shares in our books and at the broker and pays
  the fraction of a share in cash, so the account keeps its value. Open orders in that ETF are
  cancelled, and the next portfolio corrects the position. A liquidation ends as failed; start
  another one at once.
- **Whole shares only,** rounded down. A portfolio also leaves 0.5% in cash, because prices can rise
  before the orders are filled. There is no borrowed cash, and nothing is sold that is not held.

The settings are in the `execution_engine` section of `config/base.yaml`. By rules that were fixed in
advance, the costs are plausible for an account of $1,000,000. See the
[results](../docs/stage_8_evaluation_results.md) and their
[protocol](../docs/stage_8_evaluation_protocol.md).

## What stops trading on purpose

In these cases the engine does not know what is true, so it does not guess.

- **The books differ.** We add up cash, shares and orders ourselves and compare them with the
  broker's record after each session. A single difference halts trading. `settle` lists it under
  `differences`. While the books differ, `submit`, `reduce`, `liquidate` and the recovery are all
  refused.
- **Stored prices changed.** The close behind the last value of the account is different now, by more
  than 1%, and no recorded split explains it. `submit`, `settle`, `reduce` and `liquidate` refuse and
  name the ETF. Repair the stored data and run the command again. The trading state can still say
  `active`, so use `halt` until the reason is known. It needs no prices. A change of up to 1% counts
  as a correction by the source and is only logged.
- **The shares were split and not converted yet.** `submit`, `reduce` and `liquidate` refuse until
  the next session is complete and `settle` has converted the shares.
- **The trading state cannot be read.** If an entry was edited or is missing, every command here
  stops with an error.

**No command repairs differing books, changed prices or an unreadable state.** Find the cause first.

A missing price also stops `settle`, but that is easy to fix: run `python -m data_pipeline ingest`
and settle again. Sessions that were already settled stay settled.

## The parts

- **`contracts.py`** fixes units, timing, orders, fills, costs and who may trade.
- **`gate.py`** is the only way to the broker. It checks the trading state and keeps it locked until
  the broker has answered, so no halt can fall in between.
- **`broker.py`** is the simulated broker: one account that fills orders from daily prices.
- **`market.py`** reads the stored prices, volumes and dividends, and notices when they changed
  or the shares were split.
- **`sizing.py`** turns weights into whole shares to buy and sell.
- **`scheduling/schedules.py`** splits an order over the day.
- **`slippage_models/square_root.py`** gives the cost of each fill.
- **`liquidation.py`** says what an emergency liquidation sells and checks whether it worked.
- **`reconciliation.py`** compares our books with the broker's.
- **`tables.py`, `persistence.py`** (migration `20261231_11`) store all of it. Rows are only added,
  and the database itself refuses an order that does not fit the trading state.
- **`service.py`, `cli.py`** join these for one date.
- **`evaluation/`** follows the protocol with the parts above, but without the database.
  `protocol.py` locks its dates, sizes and numbers. Run it with
  `python -m execution_engine.evaluation`.

The trading state and the conditions of a recovery belong to the
[risk engine](../risk_engine/README.md). Tables:
[`docs/stage_8_data_dictionary.md`](../docs/stage_8_data_dictionary.md).

# Emergency liquidation

An emergency liquidation sells what the account holds, because a person decided that holding it is
the larger danger. Nothing in the system starts one by itself. The account is simulated.

```bash
python -m execution_engine liquidate --as-of 2026-09-04T21:00:00Z --person "A. Person" \
  --reason "Prices are wrong" --confirm "LIQUIDATE EVERYTHING"
python -m execution_engine settle --as-of 2026-09-08T21:00:00Z
```

Run `settle` for each following day until the liquidation is completed or has failed.

## Which tool for what

| | Started by | Sells | Use it when |
| --- | --- | --- | --- |
| Kill switch | the system, after a deep loss | nothing; it only stops trading | it works without you |
| Authorized risk reduction | a named person | the shares that you name, if this cannot raise the risk | some positions are too large |
| Emergency liquidation | a named person | the same fraction of every position | you want to be out of the market |

## What happens

1. **Stop:** trading is halted if it was not yet, and every open order is cancelled.
2. **Compare:** our books must match the broker's in cash, shares and orders. If anything differs,
   nothing is sold, because nobody knows what is really held.
3. **Sell:** one order for each position. By default everything is sold, at up to 20% of the assumed
   volume. A smaller fraction is rounded up to whole shares. A position with an unknown volume is
   sold in equal parts. If a position has no known price at all, the liquidation does not start.
4. **Check after each close:** the shares at the broker must be those of the start minus the ones
   sold. At the end every order must be filled, and the value of the positions must be lower than at
   the start. The one-day VaR and CVaR in dollars must not be higher. If they could not be measured,
   the result says so.

The policy is in `execution_engine.liquidation` in `config/base.yaml`. It is stored with each
liquidation, so a later change does not affect one that is already running.

The orders trade from the next session on, at the prices of that time. A liquidation limits further
losses. It does not undo earlier ones, and selling fast costs more.

## If it fails

The rest of its orders are cancelled, and trading stays halted. The reason names every problem and
what is still held.

| The reason says | What it means | What to do |
| --- | --- | --- |
| `not finished after 5 sessions` | the market was too thin for the sale | start another liquidation for the rest; think about a higher `max_participation` |
| `grew from ... to ...` | the broker holds more than at the start, so something bought | find out what bought before you sell anything |
| `are missing` | shares are gone that this liquidation did not sell | compare the broker's fills with ours, and look for a second seller |
| `still held although they were reported as sold` | the broker's fills and positions contradict each other | do not trust either until the cause is known |
| `was split` | a share split changed the number of shares during the sale, which cancelled the open order | start another liquidation at once; it counts the new shares |
| `was cancelled` | somebody or something cancelled a sale | find out who, then start another liquidation |
| `not the ones that the policy asks for` | an order is missing or has another size | treat it as an error in the system |
| `worth ..., not less than` | the sale worked, but prices rose more than the fraction sold | decide whether to sell more |
| `VaR went from` or `CVaR went from` | the sale worked, but the rest is riskier than all of it was | decide whether to sell more |

Do not start another liquidation while the shares are in doubt. It would stop at step 2 or sell from
wrong numbers.

## Going back to trading

Trading stays halted after a completed liquidation too. It shows that the risk fell, not that its
cause is gone, and the next portfolio would buy everything back. Once the cause is resolved:

```bash
python -m risk_engine reset --as-of 2026-09-11T21:00:00Z --person "A. Person" \
  --reason "Prices corrected" --confirm "RESUME TRADING"
```

This also needs passed risk checks. If it refuses, it says why.

# Run report: reviewer

- Run: `run-1`
- Verify: ok (39 events, hash chain intact)
- Outcome: finished

## Manifest

- Agent: reviewer
- Marlene: 0.1.6
- Policy: `NoPublish`
- Build: not set
- Profile hash: no profile
- Skills and tools:
  - skill **reviewer**: Language model loop `reviewer`
    - skill **model**: Ask the model for one turn
    - skill **review**: Review a plan with two lenses
      - skill **care**: An ethics lens
      - skill **justice**: An ethics lens
    - skill **grade**, output checked: Grade the plan
    - skill **publish**: Publish the plan

## Input

> Review the plan.

## Calls

- `1` **reviewer** (skill): allowed, ok
  - `1.1` **model** (model): allowed, ok
  - `1.2` **review** (skill): allowed, ok
    - `1.2.1` **care** (skill): allowed, ok
    - `1.2.2` **justice** (skill): allowed, ok
  - `1.3` **grade** (skill): allowed, **invalid output**: /score: 11 is more than 10
  - `1.4` **publish** (skill): **denied**: publishing needs a human
  - `1.5` **model** (model): allowed, ok

8 calls: 7 allowed, 1 denied.

## Sources cited

- `1.2` review cites `1.2.1` care, `1.2.2` justice

## Limits

| Limit | Used | Allowed |
|---|---|---|
| Model calls | 2 | 5 |
| Tokens | 30 | none |
| Time | 380 ms | none |
| Parallel calls per join | - | none |

## Output

> Reviewed: no concerns.

## Disclosure

```json
{
  "ai_generated": true,
  "run_id": "run-1",
  "agent": "reviewer",
  "models": [
    "mock"
  ],
  "log_hash": "06a5ca28e1fd187849bad64e2b8825145e3ed018f1beb86bcc1e8d137099cdc2",
  "marlene": "0.1.6"
}
```

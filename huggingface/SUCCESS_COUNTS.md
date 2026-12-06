# Successful-run counts

Object and Scene generation each record one event on their original channel after a successful GPU call. The Space header sums the two channels for today and the most recent 30 local dates, including today. Dates use `America/Los_Angeles`. Both periods include the history recorded before the Space was merged. Mesh extraction, camera previews, downloads, visits, and failed requests do not count.

The private dataset `CaiYuanhao/space-success-stats` stores the aggregate counts.
Add a long-lived fine-grained token with read/write permission only for that
dataset as the `SPACE_STATS_TOKEN` Secret on the **DiffusionGS** Space. `SPACE_STATS_REPO` can optionally select another
initialized private dataset. Never put tokens in repository files. The expiring
interactive OAuth login is not used as a runtime credential.

For a differently named Secret, set the non-sensitive `SPACE_STATS_TOKEN_NAME`
Variable to that name. Existing deployments use `cyh_track_liuliang`.

Recording runs in the CPU caller after the ZeroGPU worker returns, avoiding
forked-process state or temporary-disk persistence. Optimistic commits and event
IDs handle concurrent writers and uncertain commit responses without double
counting. No images, prompts, IP addresses, or user IDs are stored. An outage
does not prevent returning generated results; failed counter writes produce an
anonymous `SUCCESS_COUNT_NOT_SAVED` log entry for recovery after retries.

Badges load on page opening and update automatically after successful generation.
Cached remote reads expire after 30 seconds.

```sh
python -m unittest discover -s tests -p test_space_success_stats.py -v
```

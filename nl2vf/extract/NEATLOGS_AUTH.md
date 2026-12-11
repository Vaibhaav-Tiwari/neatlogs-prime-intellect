# Device-flow login runbook

> ## Egress: fine. A RETRACTED wrong finding is recorded here on purpose.
>
> **First attempt (2026-12-10, earlier):** `auth login --device` failed instantly with
> `{"code":"OAUTH_NETWORK_ERROR"}`. `app.neatlogs.com` TCP-connect timed out while
> `ingest.neatlogs.com` answered 401 and `github.com` answered 200. From that I concluded the
> host was unreachable from AO sandboxes and "corrected" SPEC.md §9.12/§9.18 to say the Public
> API is network-blocked rather than credential-gated.
>
> **That conclusion was WRONG, and the correction is withdrawn.** On re-test minutes later:
>
> ```
> app.neatlogs.com         200 connect=0.019792s
> ingest.neatlogs.com      401 connect=0.051966s
> api.github.com           200 connect=0.025487s
> ```
>
> `nc -vz app.neatlogs.com 443` succeeds, no proxy variables are set, and the OAuth endpoints
> answer: `/oauth/device/code` → 405 and `/oauth/token` → 405 (correct for `GET`; they exist),
> `/api/v1/public/detections` → **401**.
>
> **§9.12 and §9.18 stand as written.** The Public API is credential-gated, not unreachable, and
> that 401 is the first genuine Public API response this project has obtained. Nothing in this
> repository should cite "the Public API is unreachable from AO" as a finding.
>
> **What the transient actually was, as far as can be told:** during the failure DNS resolved
> `app.neatlogs.com` to `216.150.16.129` / `216.150.1.129`; on the successful re-test it
> resolved to `216.150.16.1` / `216.150.1.1`. Different addresses, so an edge or routing change
> fits the evidence better than a policy block. Not proven, and recorded as an observation only.
>
> **The lesson worth keeping:** a single connect timeout is not evidence of a network policy. It
> warranted a retry before it warranted a SPEC correction, and asserting the stronger claim cost
> a round trip and risked a wrong fact entering the record.

Nothing in this file was executed beyond the single blocked login attempt above. It is the exact
sequence this session will run once egress exists, written out first so the scopes, the storage
and the lifetime could be checked *before* a credential exists.

All of it was derived from the CLI's own bundled documentation and a live inspection of this
sandbox. The one thing I could not determine from here is marked **[cannot verify]** in §5.

---

## 1. The command — use `--profile`, learned from a live attempt

```bash
export NEATLOGS_HOST='https://app.neatlogs.com'
export NEATLOGS_PROJECT_ID='4df87b45-4746-48ac-9663-a1c05ed7bcdd'
export NL_PROFILE='nl2vf'

npx --yes neatlogs-cli@0.2.3 --host "$NEATLOGS_HOST" --profile "$NL_PROFILE" \
  auth login \
  --device \
  --allow-file-credentials \
  --scope configuration:write \
          observability:read \
          evaluation:write \
          evaluation:read \
          context:read \
          offline_access
```

Then **every** subsequent command must carry the same host and profile, plus
`--credential-source profile`:

```bash
npx --yes neatlogs-cli@0.2.3 --host "$NEATLOGS_HOST" --profile "$NL_PROFILE" \
  --credential-source profile --project "$NEATLOGS_PROJECT_ID" whoami --json
```

> **Why `--profile`, measured.** Running `auth status --json` without it returned
> `{"authenticated": false, "code": "MISSING_PROFILE"}` with the hint: *"Inspect `neatlogs
> profile list` and choose a profile for this exact dashboard origin … Run `neatlogs --host
> <dashboard-origin> --profile <name> auth login --device`, then keep `--host
> <dashboard-origin> --profile <name> --credential-source profile` on read commands."*
>
> OAuth credentials are "bound to the exact host, issuer, **and profile**", and
> `--credential-source auto` consults the environment first — where this project's
> `NEATLOGS_PROJECT_AUTH_KEY` lives, and an SDK project key **cannot** authenticate the Public
> API. So without an explicit profile and `--credential-source profile`, the verification reads
> would reach for the wrong credential even after a successful login. Naming the profile
> up front avoids a confusing "authenticated but every read fails" state.

### Why each flag

| Flag | Why |
| :-- | :-- |
| `--device` | The headless Device Flow. The CLI auto-selects it on a non-interactive terminal, but passing it explicitly removes the chance of it trying to open a `127.0.0.1` browser callback that cannot work here. |
| `--allow-file-credentials` | **Mandatory in this sandbox — not a preference.** See §3. |
| `--scope …` | Narrows the request. Without it, "normal human login requests the **complete CLI scope set**" — the consent page would ask the human to grant everything. |

`NEATLOGS_HOST` is required: "One of them is required for online commands; the CLI never
guesses a deployment domain." I am using `https://app.neatlogs.com`, which is the Public API
base in SPEC.md §9.9's pinned environment. There is also a `https://eu.app.neatlogs.com`
tenant — **if this project is EU-hosted, tell me before I run this**, because tokens are bound
to the exact host at login time and "stored tokens are never sent when a `--host` override
differs from the credential-bound host".

Credentials are never accepted as command-line flags, so there is no token in any command here.

---

## 2. The scopes, and why six rather than four

The four you named are the ones the decisive operations require. I am adding two:

| Scope | Why | Needed by |
| :-- | :-- | :-- |
| `configuration:write` | Detection authoring: draft, retest, revise, `code/validate`, backfills | Reward Layer 1, Gate 2A |
| `observability:read` | `GET /detections/{id}/hits` — the production labels Gate 2A compares against | Gate 2A |
| `evaluation:write` | `POST /datasets` | holdout freeze |
| `evaluation:read` | `GET /datasets`, `GET /datasets/{id}` — reading the frozen Dataset back | holdout verification |
| **`context:read`** | **`neatlogs auth status` explicitly "requires `context:read`"**, and `whoami` resolves the "authorization context". Without it I cannot verify the login I just performed. | step 3 verification |
| **`offline_access`** | Refresh tokens. "`offline_access` allows refresh tokens; it is **not** an API permission shown by `whoami`." | surviving a pause |

So `whoami` will report **five** resource scopes, not six — `offline_access` is a grant, not a
permission, and deliberately does not appear. If you were expecting six in the output, five is
the correct number.

I deliberately did **not** request: `configuration:read`, `project:read`, `project:write`,
`access:*`, `sharing:*`, `organization:*`, `billing:*`, `profile:*`, `observability:write`,
`detection:manage`. None is needed for the three unlocks, and `observability:write` and
`access:write` in particular would let this session alter observability data and grant
access — neither of which Subsystem B has any business doing.

> **Correction to SPEC.md §9.9 worth recording.** §9.9 states the CLI's embedded scope enum
> contains **10** resource scopes and lists them; `configuration:write` is not among them. The
> installed `neatlogs-cli@0.2.3` bundle actually references **20+** scopes, and
> `configuration:write` is the single most frequent (111 occurrences) — it is unambiguously
> real and requestable. §9.9's list is incomplete, which matters because
> `configuration:write` is the scope four of our operations depend on.

---

## 3. Where the credential is stored — and why the file flag is mandatory

The CLI's default is the OS keychain (`com.neatlogs.cli.oauth` on the native keyring). On Linux
it requires **libsecret and a running Secret Service**, and the README is explicit that it
"does **not** fall back to the kernel keyring or a file when that service is unavailable".

Measured in this sandbox:

| Check | Result |
| :-- | :-- |
| `libsecret*.so` | **absent** |
| `secret-tool`, `gnome-keyring-daemon` | **absent** |
| `DBUS_SESSION_BUS_ADDRESS` | **unset** (only a *system* bus socket exists) |

So there is no keychain, and **without `--allow-file-credentials` the login would fail after the
human had already approved it** — the worst possible failure, because it burns their attention
and mints a grant we cannot store.

With the flag, storage is protected plaintext: directory mode `0700`, file mode `0600`, no
symlink following, under `$XDG_CONFIG_HOME` (here `HOME=/workspace/.ao/home`). The CLI "warns
whenever it is used", so expect that warning in the output — it is expected, not a problem.

**Consequence to accept deliberately:** the access *and* refresh token will sit in a plaintext
file inside this sandbox. That is the trade for having any credential at all in a headless
environment. It is also the reason this should be **one** session's credential rather than
several, as you concluded.

---

## 4. What the human will see

1. I run the command. It prints a **verification URL** and a short **user code**, then begins
   polling.
2. I report both to you immediately. (I will report the *user code* and the URL — not the
   `device_code` the CLI polls with.)
3. The human opens the URL in any browser, signs in to Neatlogs as themselves, enters the code,
   and sees a consent page.
4. **The consent page lists only the permissions requested by this login command** — the five
   resource scopes above plus the offline-access grant. Not the full CLI scope set.
5. They approve. The CLI's poll succeeds and writes the credential. No terminal needed on their
   side at any point.

There is a device-code expiry (typically minutes), so the window is short: best to have the
human ready before I start, and I will report the code the moment it appears.

---

## 5. Lifetime, and whether it survives a sandbox pause

**Mechanism, from the CLI docs:**

- Access tokens are short-lived and "refreshed before an API request".
- "Refresh rotation is persisted back to the same credential store" — so each refresh replaces
  the stored refresh token.
- `offline_access` is what grants the refresh token in the first place.

**So: yes, a refresh token exists, and the session is designed to outlive any single access
token.** For a pause specifically:

- *Good:* the store is a file under `HOME=/workspace/.ao/home`, which is inside the persistent
  workspace rather than an ephemeral tmpfs. A clean pause/resume should keep it.
- **[cannot verify] Two residual risks I cannot rule out from here:**
  1. **Rotation versus snapshot restore.** Because refresh rotates on use, a restore from a
     snapshot *older* than the last rotation would present a superseded refresh token. Many
     OAuth servers invalidate the whole family on reuse of a rotated token, which would mean
     re-login. I cannot test this without a credential.
  2. **Absolute refresh TTL.** The docs state no maximum refresh-token lifetime, and I found
     none in the bundle. A long pause may simply expire it.

**Honest answer to "does the credential survive a pause":** probably yes for an ordinary
pause/resume, not guaranteed, and I cannot make it guaranteed. **This does not disqualify this
session from holding it** — the mitigation is cheap and I have it ready:

```bash
npx --yes neatlogs-cli@0.2.3 --host "$NEATLOGS_HOST" --profile "$NL_PROFILE" \
  --credential-source profile auth status --json    # requires context:read
```

On every resume I will run that first. If it fails, the recovery is a fresh device-flow login,
which costs the human one browser approval. What I will *not* do is let a silently-expired
credential turn into "the Public API is unreachable again" — the failure will be reported as an
auth failure, named as such.

---

## 6. Ready to run immediately after auth

```bash
# 1. Confirm the actor and the resolved scopes. Expect FIVE resource scopes
#    (offline_access will not appear) and an `nloa_`-class OAuth actor, not a project key.
npx --yes neatlogs-cli@0.2.3 --host "$NEATLOGS_HOST" --profile "$NL_PROFILE" \
  --credential-source profile --project "$NEATLOGS_PROJECT_ID" whoami --json

# 2. Confirm the credential verifies server-side.
npx --yes neatlogs-cli@0.2.3 --host "$NEATLOGS_HOST" --profile "$NL_PROFILE" \
  --credential-source profile auth status --json

# 3. Minimal read proving the Public API actually answers — the surface that has
#    401'd on every credential we have held so far (SPEC.md §9.12, §9.18).
#    list_detections over MCP already returns 15, so a non-empty list here is a
#    direct like-for-like confirmation that the Public API read path works.
npx --yes neatlogs-cli@0.2.3 --host "$NEATLOGS_HOST" --profile "$NL_PROFILE" \
  --credential-source profile --project "$NEATLOGS_PROJECT_ID" detections list --json

# 4. The read Gate 2A actually needs: hits for one existing detection.
#    `Execution Failed` = c91fc1e8-925f-4cf2-a412-169fe370794b (from list_detections).
npx --yes neatlogs-cli@0.2.3 --host "$NEATLOGS_HOST" --profile "$NL_PROFILE" \
  --credential-source profile --project "$NEATLOGS_PROJECT_ID" \
  api get_api_v1_public_detections_detectionId_hits \
  --detectionId c91fc1e8-925f-4cf2-a412-169fe370794b --json
```

Step 3 is the one that answers "is the Public API actually reachable now", because it is a read
whose expected answer I already know independently (15 active detections over MCP). A
disagreement between the two would itself be a finding.

I will report the scope list and whether each step answered. **I will not print the token**, and
`--debug` output is redacted by design but I will not use it unless a step fails.

---

## 7. Prepared but NOT to be executed: the Detection drafts

The three to seven rules specified in [DETECTIONS.md](DETECTIONS.md) would be authored as
`code` detections through:

```
POST /api/v1/public/detection-authoring        # creates a DRAFT (activation_default: false)
POST /api/v1/public/detections/code/validate   # preview; preview_required: true
POST /api/v1/public/detection-authoring/{draftId}/retest   # refresh the preview if revised
```

**And then stop.** `POST /detection-authoring/{draftId}/commit` is the Project Admin's act and
this session refuses it in code — see [`api_guard.py`](api_guard.py). So does
`PATCH /detections/{id}/status`, the governance hole, which is refused with its own reason and
covered by `tests/test_extract_api_guard.py`. Mutations are **allowlisted**, so any future
write surface is refused by default rather than becoming reachable because the credential
allows it.

What the human will need to do to activate each draft, once previewed:
`POST /detection-authoring/{draftId}/commit` with
`{"revision": <int>, "fingerprint": "<64 hex>", "approvalFingerprint": "<64 hex>",
"approve": true}`, OAuth scope `configuration:write`, headers `idempotency-key` and
`x-project-id`. A `409` means the reviewed revision moved and they are being asked to approve
something they did not read — which is the mechanism working, not a bug.

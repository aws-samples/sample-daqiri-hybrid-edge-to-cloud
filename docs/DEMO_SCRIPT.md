# DAQIRI closed-loop demo: run sheet and talk track

For the NVIDIA working session. Todd drives `scripts/present.sh` and talks over it.
Spoken register: say it the way you would to a colleague, not word for word.

Every number below comes from a run summary or a result file in `data/results/`.
Measured live numbers are from 4 Nov 2026. Estimates are called estimates.

---

## Run sheet

### Ten minutes before

1. **Start the SSM tunnel** in terminal 2 and leave it running:

   ```bash
   aws ssm start-session --target "$DAQIRI_INSTANCE_ID" \
     --document-name AWS-StartPortForwardingSession \
     --parameters '{"portNumber":["9000"],"localPortNumber":["19000"]}' \
     --profile "$DAQIRI_AWS_PROFILE" --region "$DAQIRI_REGION"
   ```

2. **Confirm the reverse tunnel** from the Spark to the Mac is up (terminal 3). If it is
   not, start it:

   ```bash
   ssh -o StrictHostKeyChecking=yes -o NumberOfPasswordPrompts=0 \
     -o PasswordAuthentication=no -o KbdInteractiveAuthentication=no \
     -N -R 9000:127.0.0.1:19000 "$DAQIRI_SPARK_HOST"
   ```

3. **Warm up** (terminal 1):

   ```bash
   scripts/present.sh --warmup --bootstrap
   ```

   What it does: checks the Mac SSM tunnel on 127.0.0.1:19000, checks that the Spark
   reaches the cloud port 127.0.0.1:9000 through the reverse tunnel, then publishes a
   fresh v0 bundle on EC2. The live bootstrap step will offer to reuse that v0, so there
   is less dead air. The warm v0 is valid for 45 minutes, or until an outer loop
   publishes v1. Drop `--bootstrap` to only check the tunnels and change nothing.
   If the warm-up fails, plan on REPLAY and move on.

4. **Terminal**: about 160 columns by 45 rows, large font, dark theme. Check with
   `stty size`. Smaller works, the callout panel hides itself below 120 columns
   (press `c` to bring it back).

5. **Launch**: `scripts/present.sh`

### Keys

| Key | Does |
|---|---|
| Enter or Space | advance, or select the highlighted choice |
| Up / Down | move between choices |
| `b` | back one screen (does not re-run anything) |
| `c` | show or hide the callout panel |
| `n` | show or hide presenter notes (keep hidden while sharing unless you need them) |
| `d` | jump to the deep dives |
| `r` | switch to REPLAY right now, keeping your place |
| `q` | quit |

### Timing

Measured live wall clock for a whole loop (bootstrap, run 1, outer loop, run 2):
**CNN 106 s, Decider 181 s**. Most of the Decider's extra time is two model loads of
about 30 s each. Both gates back to back is about 5 minutes of machine time. You talk
over all of it.

| Section | Full path (about 15 min) | Short path (about 7 min) |
|---|---|---|
| 1. Cold open, mode | 1:00 | 0:45 |
| 2. Preflight | 0:20 | 0:15 |
| 3. Request and Instrument Registry | 2:00 | 1:15 |
| 4. Gate choice | 0:45 | 0:20 |
| 5. Bootstrap | 0:15 (warm v0) | 0:15 |
| 6. Run 1 | 2:00 | 1:00 |
| 7. Escalations | 0:45 | 0:20 |
| 8. Outer loop | 1:45 | 1:00 |
| 9. Run 2 and results | 2:30 | 1:15 |
| 10. Deep dives | 3:00 (two dives) | skip |
| 11. Final table and close | 1:00 | 0:45 |

Short path: REPLAY or LIVE, choose CNN, skip the deep dives, go straight to the
final table with `d`, then pick "Final before / after results table".

---

## Say these caveats plainly

> - **The spectra are synthetic**, from `instrument/spectra.py`, and the novel compound
>   is cleanly separated from the known ones. Perfect scores mean the task is easy.
> - **DAQIRI ran over loopback** on the Spark, socket engine for the loop and DPDK
>   software reorder for the benchmark. Not ConnectX-7 raw Ethernet at line rate.
> - **The Decider gate of 0.448 came from one calibration run** on seed 11, scored on
>   seed 7, with a thin margin: lowest known confidence 0.483, highest novel 0.412.
>   At its default 0.9 rule it escalates every window on this task.
> - **Instrument Registry rates are planning estimates**, not graph facts. The DAQIRI overlay is
>   inferred at 0.5 and never written to the graph.
> - **The WAN hop runs through the Mac**, because the account has VPC Block Public
>   Access set to block ingress. No internet port is open.

---

## Talk track

Each section: what you say, what you press, what the room sees, and the numbers to
expect.

### 1. Cold open (mode screen)

**Say:**
"Hey everybody, I'm Todd Portier. I'm going to give you a quick rundown of the
problem, the constraint we're working with, and then I'm going to run the thing live
so you can see it close the loop.

Here's the problem. An instrument like a 15 Tesla FTICR can throw off data faster
than any wide-area network can carry it. So how do you get AI to make decisions on
that data in real time, when you can't ship it all to the cloud? You split the work.
The DGX Spark next to the instrument decides fast. AWS learns from the cases the
edge couldn't settle, and sends a better model back.

I've got three ways to run this. LIVE is the real Spark and the real EC2 instance.
OFFLINE is the same code on this laptop. REPLAY is a recording of the live run from
this morning, in case the network decides to have opinions."

**Do:** highlight LIVE, press **Enter**. (Mixed audience or shaky network: REPLAY.)

**They see:** the pipeline strip across the top: Registry, DAQIRI, Triage, WAN,
Outer loop, Run 2. The status legend: emerald is measured on hardware, amber is an
estimate, red is simulated or not built.

### 2. Preflight

**Say:** "First thing, check the path. The Spark gets to AWS through a reverse SSH
tunnel to this Mac, then a Systems Manager port forward to the receiver on EC2. The
account blocks internet ingress, so there's no open port anywhere."

**Do:** wait for the two green "ok" lines, press **Enter**.

**If it fails:** the screen shows STEP FAILED and the exact restart commands. Don't
debug in front of the room. Choose **Switch to REPLAY** and say: "That's the network
having opinions. Here's the same run from this morning." Fix the tunnel in terminal 2
while you talk, if you want LIVE back later.

### 3. Decision 1: the request, then Instrument Registry

**Say:** "Let's start where a scientist starts. How does somebody figure out which
instrument to use today? Usually they ask around. We built Instrument Registry, a
knowledge graph of the lab's instruments, where every edge carries a confidence and a
source."

**Do:** choose **Preset**, press **Enter**. (Custom works; the preset is the one we
rehearsed.)

**They see:** the ranking. The 15 T FTICR mass spectrometer first at 4.65, the 9.4 T FTICR
at 1.80, a benchtop FTMS in Lab B at 0.65, two instruments excluded for having no FT capability. Then
the edges that matched: 0.85 and 0.90 from vendor docs, 0.70 from the web. Then the amber LATENCY GAP bar.

**Say:** "So it picks the 15 Tesla, and it tells you why. Two capability edges, both
at 0.85, both from vendor docs. And a transient capture unit sits in the same lab,
which taps the raw transient. Pretty slick. But look at the amber bar. Nothing in
the graph says anything about real-time triage. That's the hole DAQIRI fills.

The overlay down here is amber on purpose. It's inferred at 0.5, we compute it
locally, and we never write it back to the graph. The rates, 0.1 to 1 gigabit raw and
1 to 100 megabits over the WAN, are planning estimates."

**Do:** press **c** if the callout is hidden. Press **Enter**.

### 4. Decision 2: the edge gate

**Say:** "Now the question for this crowd. What should decide at the edge? We have
two options running on the GB10. A signature library plus a small CNN, about a third
of a millisecond per window, and it learns by retraining. Or Strands Decider 2B, about
113 milliseconds per window, and it learns when you edit the library text it reads.
Its weights never change."

**Do:**
- **NVIDIA engineering audience:** choose **Both, back to back**.
- **Mixed audience or short on time:** choose **Signature library + CNN**.

**OFFLINE only:** a Decider choice falls back to CNN, and the screen says so. Say it
out loud: "Offline, this runs the CNN. The Decider only runs on the Spark."

### 5. Bootstrap

**Do (LIVE):** if the warm-up ran, choose **Use the warm-up v0**. Otherwise choose
**Bootstrap a fresh v0 now** and talk through it.

**Say:** "The cloud trains a starting model, v0, on four known signatures and
publishes it with a sha256. The edge checks that hash before it uses anything. v0 has
never seen the compound we're about to throw at it."

**Do:** press **Enter**.

### 6. Run 1

**They see:** a 40-cell grid fill in. Green is decided at the edge, orange is
escalated. Counters and a latency trace on the right.

**Expect:** 30 decided at the edge, 10 escalated, escalation rate 25%, known classes
30 of 30 correct, 1280 of 1280 DAQIRI datagrams, 0 dropped. CNN p50 about 0.33 ms.
Decider p50 about 112 ms.

**Say:** "Same stream every time, seed 7. DAQIRI receives it on the Spark, and the gate
decides each 32-spectrum window. The orange cells, that's the novel compound. v0 has
never seen it, so the edge doesn't guess. It escalates.

[Both gates] Watch the Decider. It's about 300 times slower per window, and DAQIRI just
buffers the stream while it works. Receive drained over about 4.5 seconds instead of
0.16, with nothing lost."

**While LIVE runs:** the screen shows elapsed time against the rehearsal total. Use
the time: "This is the real Spark. The whole loop took 106 seconds for the CNN in
rehearsal, 181 for the Decider, mostly model loads."

**Do:** press **Enter** (once to skip the animation if needed, again to move on).

### 7. Decision 3: the escalations

**Say:** "Here's what the edge couldn't settle. Ten windows. So what should the cloud
do with them?"

**Do:** choose **Send the escalations to the cloud outer loop**. (Skip only if you're
out of time; it jumps to the deep dives.)

### 8. Decision 4: the outer loop

**They see:** verdict squares fill in, then "10 of 10 correct against ground truth",
novel recall 1.0, precision 1.0. An example verdict with peaks. A retrain bar, then the
retrain time, held-out accuracy and the bundle sha256.

**Expect (REPLAY rehearsal):** retrain 1.694 s for the CNN cycle and 1.734 s for the
Decider cycle on the A10G, 15 epochs, held-out accuracy 1.0. Example: window 0, peaks at
0.272, 0.661, 0.718 against true 0.27, 0.66, 0.72, action TRIGGER_MS3_FRAGMENTATION.

**Say:** "Claude on Bedrock looks at each escalated window and says what it is. Here's
one. Peaks at 0.272, 0.661 and 0.718. The true peaks are 0.27, 0.66 and 0.72. It
calls it novel and says fragment it.

Here's the part I want to drive home. Those verdicts are the only labels the new class
gets. Claude never sees the ground truth. We only use ground truth afterward, to score
it. Then the A10G retrains in a few seconds and publishes a bundle with a sha256,
and the edge refuses anything that doesn't match."

**OFFLINE:** the reasoner line reads "fallback" in red. Say: "Offline, a labeled peak
matcher stands in for Claude."

**Do:** press **Enter** to start run 2.

### 9. Run 2 and the results

**Expect:** 40 decided at the edge, 0 escalated, 0%. Novel compound 10 of 10 decided
at the edge, correct.

**Say:** "Same stream, same seed. The only thing that changed is the bundle. And
there's no orange. The compound that went to the cloud a minute ago is now handled at
the edge."

**Do:** press **Enter**. The results screen shows the big number: 25% to 0%.

**Say:** "Twenty-five percent to zero, and the new compound decided at the edge. The
edge does what has to happen in instrument time. The cloud does what needs context and
GPUs. Now the caveats, because this is synthetic data and the task is easy." Then
read the caveats box above, briefly.

**Do:** press **Enter** for the deep dives.

### 10. Decision 5: deep dives

**NVIDIA engineers:** DAQIRI on the Spark, then the two learning paths.
**Security or platform folks:** the security path.
**Mixed audience:** what is real vs synthetic.
Always end on the final table. `b` returns to the menu.

- **DAQIRI on the Spark.** Expect 118.6 million packets in the default 10 second
  window, about 95 Gb/s, zero timeout batches. Say: "This is the software reorder over
  loopback on the GB10. It keeps up with no timeouts. It's loopback, not ConnectX-7 at
  line rate, and I'd love your help getting that number."
- **The security path.** VPC Block Public Access on ingress, SSM for the WAN hop,
  private endpoints for Bedrock and S3. Say: "The edge holds no AWS credentials. It
  speaks one framed TCP protocol to the receiver, and that's it."
- **Two learning paths.** CNN 0.335 ms and retrain, Decider 112.7 ms and a library
  entry, novel-1 at 0.271, 0.662, 0.717. Say: "One learns by changing weights, the
  other by changing what it reads. The question I'd put to you is which one fits which
  instrument."
- **Real vs synthetic.** Read both columns.
- **Next step.** Red, NOT BUILT. Say: "The next step is plugging in a colleague's
  autonomous researcher agent, so it proposes experiments and runs them through this
  loop. None of that is built. If you want to build it with us, that's the ask."

### 11. Final table and close

**Do:** choose **Final before / after results table**. The callout hides to give the
table the full width.

**Say:** "Every cell here comes from a run summary, and the color tells you where the
number came from. The point is a loop: the instrument talks to the edge, the edge asks
the cloud only about what it can't settle, and the cloud sends back a model the edge
can verify. Happy to take questions."

Then stop talking and let them read.

---

## Branches

| Situation | Path |
|---|---|
| NVIDIA engineering audience | LIVE, Both gates, deep dives: DAQIRI, learning paths, final |
| Mixed audience | REPLAY or LIVE, CNN, deep dive: real vs synthetic, final |
| Under 8 minutes | the short path above |
| Preflight fails | Switch to REPLAY on the failure screen |
| A live step fails mid-run | the error panel offers Retry, Switch to REPLAY, or Continue. Choose REPLAY. You keep your place: the request and gate stay, the recorded run fills in |
| A live step hangs | press `r`. REPLAY takes over at the current step. The hung command is ignored |
| No network at all | `scripts/present.sh --mode replay` |

REPLAY defaults to the `scripts/demo.sh` rehearsal (`data/results/demo_1793797453`
and `demo_1793797577`). `--replay-source first` plays the first live loops in
`data/results/closed_loop_live/`.

---

## Likely questions

**What is real here, and what is emulated?**
Real: DAQIRI 2026.7.0 on the Spark, both gates on the GB10, the WAN path, the EC2
receiver, S3, Claude on Bedrock, the A10G retrain, and the sha256 check on the pull.
Emulated: the spectra. The novel compound is cleanly separated, so the task is easy.

**Is that DAQIRI at line rate?**
No. The loop used the socket engine over loopback. The benchmark is DPDK software
reorder over loopback, about 95 Gb/s with zero timeouts. ConnectX-7 raw Ethernet at
line rate is the next measurement, and we would want a second traffic source.

**How do you trust the Decider's 0.448 gate?**
We don't fully, yet. It came from one calibration run on seed 11 and was scored on
seed 7, and the margin is thin, 0.483 against 0.412. The next step is more calibration
data and a reliability curve on held-out spectra.

**Why not send everything to S3 and process it there?**
The raw rate is far above what a WAN carries, and RDMA does not cross the WAN. You
have to reduce and decide at the edge, and you want those decisions in instrument
time.

**Why an EC2 receiver instead of writing to S3 from the edge?**
Credentials and the bucket layout stay on the AWS side, the WAN leg is one persistent
connection, and orchestration attaches at the receiver. The edge holds no AWS
credentials.

**Why does the WAN go through your laptop?**
The account has VPC Block Public Access blocking ingress. The SSM session gives an
IAM-authenticated, TLS path with no open port. Production would use Direct Connect
with MACsec or a TLS tunnel. That part is not built.

**What happens if Claude returns something wrong or malformed?**
The action is restricted to four values. Anything invalid maps to FLAG_FOR_HUMAN. A
failed live call falls back to a labeled peak matcher, and the summary says so.

**Does int8 quantization lose science?**
It loses precision. One scale per chunk can squeeze small peaks next to a big one,
which matters for wide dynamic range. For real spectra we would test per-channel
scaling or FP16 and compare peak lists before and after.

**Where do the Instrument Registry data rates come from?**
They are planning estimates, about 10 to 100 MB per FIA-MRMS transient set at
seconds-scale cadence. They are not in the graph, and the screen shows them in amber.

**What would it take to run this on a real instrument?**
Real transients from a transient capture unit through DAQIRI, the raw stream type on
ConnectX-7, and a calibration run on real spectra before trusting either gate.

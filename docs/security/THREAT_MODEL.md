# Threat model: DAQIRI Hybrid Edge-to-Cloud

Scope: the code in this repository and the AWS resources created by `infra/` in the default `ingest_mode=ssm`. Differences for `ingest_mode=direct` are called out. The edge host, the instrument network and the operator workstation are customer-owned and are in scope only for what this code does on them.

## Assets

| Asset | Why it matters |
|---|---|
| Escalated windows and manifests in S3 | Experimental data; integrity drives the retrain |
| Model bundles in S3 (`models/`) and `models/latest.json` | Code-adjacent artifact loaded by the edge; a tampered model changes edge decisions |
| Code bundle in S3 (`code/closed_loop_bundle.tgz`) | Executed as root on the instance by the bootstrap |
| Instance role credentials | Grant S3 and Bedrock access |
| Bedrock usage | Cost |
| Receiver availability | The loop stalls if the receiver is down |

## Trust boundaries and data flows

```
[Instrument] --(1) UDP/RDMA, lab LAN--> [Edge GPU host: DAQIRI, gate]
[Edge] --(2) TCP to 127.0.0.1:9000--> SSH reverse tunnel --> [Operator workstation]
[Operator] --(3) SSM port forwarding (TLS, SigV4)--> [EC2 receiver, 127.0.0.1:9000]
[EC2] --(4) HTTPS via S3 gateway endpoint--> [S3 landing bucket]
[EC2] --(5) HTTPS via Bedrock interface endpoint--> [Bedrock: Claude Sonnet 5.5]
[S3 models/] --(6) MODEL frame back over (3)(2)--> [Edge] (sha256 verified before apply)
[Operator] --(7) SSM SendCommand + S3 code bundle--> [EC2 bootstrap] (sha256 verified before extract)
```

## STRIDE analysis

### Boundary 1: instrument to edge (lab LAN)

| Threat | Mitigation | Residual |
|---|---|---|
| Spoofed or injected instrument packets (S, T) | Out of scope for the stack. DAQIRI is a LAN-only capture path; the README states it belongs on an isolated, lossless instrument network | Customer responsibility. Documented |
| Flood of packets (D) | DAQIRI buffers bursts; the gate drops nothing at tested rates (1.5 Gb/s optimized path). Overload shows as lost packets, not as a crash | Accepted for a PoC |

### Boundaries 2 and 3: edge to EC2 receiver (WAN)

The frame protocol (`edge/protocol.py`) is a 9-byte header and payload over TCP with **no authentication or encryption of its own**. The design places it inside authenticated, encrypted tunnels instead.

| Threat | Mitigation | Residual |
|---|---|---|
| Unauthenticated peer connects to the receiver (S) | `ssm` mode (default): no public IP, no inbound security group rule, receiver binds `127.0.0.1`. The only path is a Session Manager port-forward, which requires IAM `ssm:StartSession` on the instance. VPC Block Public Access (block-ingress) on the test account. `direct` mode is **test-only**: ingress from one operator CIDR set by `allowed_ingest_cidr`, which must parse as IPv4 and be no broader than `/24`; synth prints a test-only warning | In `direct` mode, anything at the allowed CIDR can write frames into the bucket and request the model bundle, with no TLS. The README labels direct mode test-only and not for production. A production ingest would add mutual TLS or signed frames |
| Eavesdropping or tampering on the WAN (I, T) | Session Manager encrypts with TLS. The edge-to-operator leg is an SSH tunnel | The receiver trusts the tunnel. No end-to-end message signing |
| Memory exhaustion by a forged frame length (D) | `read_frame` rejects any declared payload over 64 MiB before allocating (`MAX_FRAME_PAYLOAD`, tested in `tests/test_protocol.py`) | A peer inside the tunnel can still send many 64 MiB frames; limited by the tunnel's throughput and a single operator session |
| Malformed headers or payloads (T, D) | Magic bytes and kind are validated; payload JSON headers are parsed with `json.loads`, never `eval` or pickle | — |
| Path traversal through attacker-chosen S3 keys (T) | Edge-supplied run IDs pass `_safe_id` (alphanumerics plus `-_.`, no `..`, at most 128 chars) and window numbers are cast to `int` before they form a key. Keys are confined to fixed prefixes (`escalations/`, `runs/`) | — |
| Repudiation of uploads (R) | S3 server access logs to a separate bucket; VPC flow logs; CloudTrail records SSM sessions | — |

### Boundary 4: EC2 to S3

| Threat | Mitigation | Residual |
|---|---|---|
| Public exposure of the bucket (I) | Block Public Access on both buckets; TLS-only bucket policy; SSE-S3 | For production, use SSE-KMS with a customer managed key so decrypt access is a separate, auditable grant |
| Exfiltration from the VPC to other buckets (I) | S3 gateway endpoint policy allows only the landing bucket (principals in this account) and read-only access to the four AWS-owned buckets SSM Agent needs in the Region | — |
| Loss or overwrite of data (T, D) | Versioning on both buckets (noncurrent versions kept 30 days); buckets retained on stack delete; the role has no delete permission | No Object Lock |
| Over-privileged role (E) | `s3:GetObject`/`s3:PutObject` on landing-bucket objects and `s3:ListBucket` on the bucket only. No delete | Object wildcard within the one bucket is required for run-time keys (cdk-nag IAM5 suppression) |
| Credential theft from the instance (S, E) | IMDSv2 required; no SSH; no inbound path; role is the only credential | — |

### Boundary 5: EC2 to Bedrock

| Threat | Mitigation | Residual |
|---|---|---|
| Role used to call other models or APIs (E) | `bedrock:InvokeModel` only, on the single `us.anthropic.claude-sonnet-5-5` inference profile and its backing foundation models. The Bedrock runtime endpoint policy allows the same action on the same ARNs, and only for principals in this account | — |
| Prompt injection from escalated data (T) | Claude receives a numeric peak summary of the window and the known signature library, not free text from the instrument. Responses are parsed as JSON and coerced by `normalize_verdict`: a reply without `is_novel` raises, a class outside the known set is dropped, and an action outside the allowed set becomes `FLAG_FOR_HUMAN` | A crafted spectrum could still steer a numeric verdict; the next control is held-out evaluation in the retrain |
| Data leaving AWS (I) | Bedrock is reached through a VPC interface endpoint; Bedrock does not use inputs for training. Data is synthetic | — |
| Cost runaway (D) | One call per escalated window, sequential, bounded by the escalation count per run; `max_tokens` 1024 | No budget alarm in the stack. Accepted for a PoC; noted under next steps |

### Boundary 6: model pull-back to the edge

| Threat | Mitigation | Residual |
|---|---|---|
| Tampered or corrupted model bundle (T) | The edge applies a bundle only if its sha256 and byte count match the header; `torch.load(weights_only=True)` after the hash check, so the loader never unpickles arbitrary objects | The receiver computes the sha256 and sends it in the same frame as the bundle (`receiver/receiver.py`, MODEL reply). That catches corruption and truncation, **not tampering** by anyone who can write to `models/` in the bucket or who controls the receiver. Write access to `models/` is limited to the instance role. **Production step:** sign each bundle when it is published (for example with an asymmetric AWS KMS key or AWS Signer) and verify the signature on the edge against a public key provisioned out of band, before `torch.load` |
| Poisoned or mislabeled retrain from LLM labels (T) | The labels that train the next model come from Claude, automatically. Verdicts are schema-validated, labels outside the known set are dropped, ground truth is never passed to Claude, and each cycle reports held-out test accuracy | **This loop can be poisoned.** A wrong verdict, or an escalated window crafted to steer the verdict, becomes a training label, and the retrained model is published to `models/latest.json` and pulled by the edge without a human in the loop or an accuracy gate. Accepted for a PoC on synthetic data only. **Production steps:** (1) human review of the labels, or at least of every new or changed class, before they enter the training set; (2) promote a model to `latest.json` only when it meets a held-out accuracy threshold that does not regress any known class; (3) keep the previous model and a one-step rollback; (4) keep label provenance (model, prompt, window) in the curated dataset, which the PoC already records |
| Edge credentials through the legacy S3 puller (S, E) | The closed loop pulls models over the receiver connection, so the edge holds no AWS credentials. `feedback/edge_pull.py` is marked legacy and optional; it validates `model_id` with the same `safe_id` rule as the receiver and refuses a `model_key` outside `models/` | If someone runs `edge_pull.py`, the edge needs S3 read credentials. Scope them to `models/` in the one bucket |

### Boundary 7: operator to EC2 bootstrap

| Threat | Mitigation | Residual |
|---|---|---|
| Tampered code bundle executed as root (T, E) | `scripts/ec2_bootstrap.sh` verifies the bundle sha256 supplied by the operator before extraction and rejects archives with absolute or `..` paths | Relies on the operator computing the hash from a trusted build |
| Command injection through bootstrap arguments (T) | Bucket (S3 naming rules), sha256 (64 hex), Region and port (1 to 65535) are validated against strict patterns, all variables are quoted, and bind accepts only `127.0.0.1` or `0.0.0.0` | — |
| Unauthorized operator (S) | SSM `SendCommand` and `StartSession` require IAM; CloudTrail logs them | — |

## Out of scope

- Hardening of the customer's edge host, instrument LAN and operator workstation.
- DAQIRI itself (NVIDIA open source, Apache-2.0).
- An Instrument Registry graph service. The Instrument Registry intake reads only a local JSON snapshot (by default the synthetic sample) and makes no network calls.

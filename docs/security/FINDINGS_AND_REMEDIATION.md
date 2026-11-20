# Findings and remediation

Results of the automated scans on this repository, the fixes made before public release, every suppression and its reason, and the residual risks accepted for the proof of concept.

## Tools

| Tool | Version | Scope |
|---|---|---|
| Automated Security Helper (ASH) | 3.2.4 | Whole repository, clean clone: bandit, semgrep, checkov, cdk-nag, detect-secrets, npm-audit (see [ASH results](#ash) for scanners that were not installed in the scanner image) |
| pip-audit | 2.10.1 | Every pinned Python dependency, transitive included: [`requirements.txt`](../../requirements.txt) and [`infra/requirements.txt`](../../infra/requirements.txt) |
| CycloneDX SBOM (`cyclonedx-py`) | 8.0.1 | The same two dependency sets, CycloneDX 1.6 JSON with licenses |
| cdk-nag, AwsSolutions pack | 2.38.2 | Synthesized `DaqiriPocStack` (aws-cdk-lib 2.275.0, CDK CLI 2.1147.0), both `ingest_mode=ssm` and `ingest_mode=direct`. Runs on every synth; any unsuppressed finding fails `cdk synth` |
| checkov | 3.2.469 | The synthesized CloudFormation template, both modes |
| pytest | 86 tests | Unit and integration tests, run against the pinned dependency set |

## Current results

### Dependencies

| Set | Packages | Known vulnerabilities | SBOM |
|---|---|---|---|
| `requirements.txt` (operator machine, tests, presenter, optional image pipeline) | 42 | 0 | [`dependencies/sbom-requirements.cdx.json`](dependencies/sbom-requirements.cdx.json) |
| `infra/requirements.txt` (CDK app) | 14 | 0 | [`dependencies/sbom-infra.cdx.json`](dependencies/sbom-infra.cdx.json) |

Raw output: [`dependencies/pip-audit-requirements.json`](dependencies/pip-audit-requirements.json), [`dependencies/pip-audit-infra-requirements.json`](dependencies/pip-audit-infra-requirements.json). Every SBOM component carries a license.

PyTorch on the target hosts is not installed from these files. The EC2 receiver uses the torch the AWS Deep Learning AMI ships (the stack pins the PyTorch 2.14 AMI family by SSM parameter), and the DGX Spark uses the torch in NVIDIA's DAQIRI container (2.10). `torch==2.14.1` in `requirements.txt` is only for local tests.

### cdk-nag

| Mode | Compliant | Suppressed | Errors |
|---|---|---|---|
| `ssm` (default) | 22 | 3 | 0 |
| `direct` (test only) | 22 | 3 | 0 |

Reports: [`cdk-nag-report-ssm.csv`](cdk-nag-report-ssm.csv), [`cdk-nag-report-direct.csv`](cdk-nag-report-direct.csv). A negative check (a scratch stack with one non-compliant bucket) confirmed that an unsuppressed finding fails `cdk synth` with this cdk-nag and CLI.

### checkov

`ssm` mode 76 passed, 0 failed, 4 skipped. `direct` mode 75 passed, 0 failed, 5 skipped. Every skip is listed under [Accepted suppressions](#accepted-suppressions).

### ASH

ASH 3.2.4 on a clean clone of the release candidate (commit `837cb5a`, the root commit of this fresh history; the commit after it adds only this report):

| Severity | Unsuppressed |
|---|---|
| Critical | 0 |
| High | 0 |
| Medium | 0 |
| Low | 302 |

9 findings are suppressed, each with a reason under [Accepted suppressions](#accepted-suppressions): 1 semgrep (inline), 4 detect-secrets (`.ash/.ash.yaml`, synthesized template only) and 4 checkov (resource metadata). The Low findings are bandit informational rules, almost all B101 (`assert`) in `tests/`.

grype, syft, opengrep and cfn-nag reported MISSING (not installed in the scanner image), and the agent-audit scanner skipped itself. Dependency coverage comes from pip-audit and the CycloneDX SBOMs above; CloudFormation coverage from cdk-nag and checkov.

Full output: [`ash/executive-summary.md`](ash/executive-summary.md), [`ash/security-report.md`](ash/security-report.md).

## Remediated

### Second review round

| # | Finding | Fix |
|---|---|---|
| R1 | Live, API-key-protected Instrument Registry endpoint hard-coded in `demo/registry_match.py`, with a `--live` path | Removed the endpoint, the `--live` flag and the network call. The intake reads only a local snapshot; a test asserts the module has no URL and rejects `--live` |
| R2 | Instrument Registry sample derived from a real facility's instrument graph | Replaced with a fully synthetic sample of an invented lab, generated from source alone by `scripts/make_synthetic_registry_sample.py` (deterministic, no input files). A test asserts the committed sample equals the generator's output. Removed `scripts/make_public_sample.py`, the private name map loader, the scrub code, the `--real-names` flags and the denylist tests that read private files |
| R3 | Internal references: internal Git clone URL, an internal account-tool name in `receiver/receiver.py`, a personal machine in `edge/decider.py` | Removed. The README clone URL is a public placeholder. Also renamed `data/results/atomvision_mac_*.json` to `atomvision_*.json` and changed their `host` field to `local CPU` |
| R4 | Media | Audited both videos (frames every 2 s and a transcript of the narration), the pptx (all XML, notes, metadata, embedded media), the draw.io files and all PNGs. No partner, internal or personal names, account IDs, hosts or console screens. The pptx carried two personal names in template metadata (last editor, an empty comment-author list) and a template "reviewed" footer on the slide master; `assets/architecture/build_ra.py` now scrubs them on every build and was run on the committed file |
| R5 | Facility-derived content in Git history | Published from fresh history: a new branch with no parent commits |
| R6 | Loose dependency versions, old `aws-cdk-lib`, undeclared torch | Exact pins in `pyproject.toml`; full transitive locks in `requirements.txt` and `infra/requirements.txt`; `aws-cdk-lib` 2.150.0 to 2.275.0 with CDK CLI 2.1147.0 and cdk-nag 2.38.2; torch declared (optional extra for local tests, and the AMI and container versions documented). Running the tests on the pinned set also found an undeclared dependency (Pillow, for the AtomVision pipeline), now pinned |
| R7 | Direct ingest mode exposes an unauthenticated, unencrypted port; `allowed_ssh_cidr` was misnamed | Direct mode is labeled test-only and not for production in the README, the stack and the security group rule description, and `cdk synth` prints a warning when it is selected. Renamed to `allowed_ingest_cidr`, which must parse as IPv4 and be no broader than `/24`. The old name fails with a message pointing to the new one |
| R8 | Description said "synthetic only" although the image pipeline uses NIST AtomVision | Attribution (title, author, DOI, CC BY 4.0, paper) in the README and in [`THIRD-PARTY-NOTICES.md`](../../THIRD-PARTY-NOTICES.md); data statements corrected |
| R9 | `feedback/edge_pull.py` used `model_id` from `latest.json` in a file path without validation, and needs S3 credentials on the edge | Shared `safe_id` rule moved to `edge/protocol.py` and used by both the receiver and `edge_pull.py`; `model_key` must stay under the model prefix. Tests cover traversal attempts. The module is marked legacy and optional; the closed loop does not use it |
| R10 | Recommendation: VPC endpoint policies | S3 gateway endpoint: landing bucket (principals in this account) plus read-only access to the AWS-owned buckets SSM Agent needs. Bedrock runtime endpoint: `bedrock:InvokeModel` on the one inference profile and its foundation models only |
| R11 | Recommendation: LLM-label poisoning and bundle signing | Threat model and README now state the poisoning and mislabeling risk of the automatic retrain loop, and recommend human review of labels, a holdout accuracy gate before promotion, rollback, and signed bundles verified at the edge |
| R12 | Recommendation: SSE-KMS | Documented as the production option for both buckets |
| R13 | The explainer videos were rendered with Remotion, which is source-available and requires a paid Company License for organizations of 4 or more people; no Amazon license was found | Re-rendered both videos with HyperFrames 0.8.216 (Apache-2.0) from the same scene code, through a frame shim we wrote (no Remotion code copied or installed). Parity against the previous renders: same frame count, resolution and frame rate; mean SSIM 0.986 for both videos with no frame below 0.983; integrated loudness within 0.2 LUFS. Posters regrabbed from the new renders. Metadata now reads "Rendered with HyperFrames". Music and sound effects are Adobe Stock tracks, now credited in [`THIRD-PARTY-NOTICES.md`](../../THIRD-PARTY-NOTICES.md) |

### First review round

| # | Finding | Fix |
|---|---|---|
| 1 | Receiver reachable from the internet on an unauthenticated port | Default `ingest_mode=ssm`: no public IP, no inbound security group rule, receiver binds `127.0.0.1`; access only through SSM port forwarding |
| 2 | Unbounded frame length (memory exhaustion) | `read_frame` rejects payloads over 64 MiB before reading; tests in `tests/test_protocol.py` |
| 3 | Bootstrap started the receiver on `0.0.0.0` | Bind is a validated argument, default `127.0.0.1` |
| 4 | Bootstrap did not validate bucket name or Region | Strict patterns for bucket, Region, port range and sha256 |
| 5 | Bedrock permissions broader than needed | `bedrock:InvokeModel` only, on one inference profile and its foundation models |
| 6 | Unused CloudWatch Logs permissions | Removed |
| 7 | S3 permissions included unused actions | `s3:GetObject`, `s3:PutObject` on objects and `s3:ListBucket` on the bucket only |
| 8 | No VPC flow logs | Flow logs to CloudWatch Logs, 30 days, KMS-encrypted |
| 9 | No S3 server access logs | Dedicated, versioned log bucket |
| 10 | IMDSv1 allowed | IMDSv2 required |
| 11 | No detailed monitoring | Enabled |
| 12 | Interface endpoint security groups open to `0.0.0.0/0` | HTTPS from the VPC CIDR only |
| 13 | Receiver security group allowed all egress | TCP 443 only |
| 14 | Environment-specific values in committed files | Git-ignored `.env.local`; `.env.example` ships placeholders |
| 15 | CDK auto-delete Lambda with bucket-delete rights | Removed; buckets retained and emptied explicitly in Cleanup |
| 16 | Buckets not versioned | Versioning on, noncurrent versions expire after 30 days |

## Accepted suppressions

### ASH (inline in source)

| Rule | Location | Reason |
|---|---|---|
| semgrep `use-defused-xml` | `assets/architecture/pptx_to_drawio.py`, `xml.sax.saxutils.quoteattr` import | Used only to escape attribute values for output; the script parses no XML |
| semgrep `dangerous-subprocess-use-audit` | `demo/run_demo.py` (two calls), `tests/test_e2e_table.py` | Argv lists with no shell. `run_demo.py` builds its `ssh` and `aws` argv in-module from operator-supplied flags and `DAQIRI_*` environment variables, which `build_parser` validates against strict patterns (so no value can start with `-` and be read as an option), and `ssh` gets `--` before the host. The test runs `sys.executable -m bench.e2e_table`, with no external input |
| semgrep `pickles-in-pytorch` | `edge/signature_library.py`, model load | `torch.load(..., weights_only=True)` refuses arbitrary pickled objects, and it runs only after the bundle's sha256 and byte count match |

### ASH (repository config, [`.ash/.ash.yaml`](../../.ash/.ash.yaml))

Scoped to the synthesized template `infra/cdk.out/DaqiriPocStack.template.json`, which `cdk synth` generates and is not committed.

| Rule | Reason |
|---|---|
| detect-secrets `SECRET-BASE64-HIGH-ENTROPY-STRING` | The matches are CDK logical IDs with hash suffixes. The stack defines no secrets |
| detect-secrets `SECRET-SECRET-KEYWORD` | The match is the launch template property `HttpTokens: required`, which enforces IMDSv2 |

### checkov (CloudFormation metadata on the resource)

| Rule | Resource | Reason |
|---|---|---|
| CKV_AWS_18 | `AccessLogBucket` | It is the server access log destination; logging it to itself would recurse |
| CKV_AWS_115, CKV_AWS_116, CKV_AWS_117 | `CustomVpcRestrictDefaultSGCustomResourceProvider` (CDK framework Lambda) | Runs only during CloudFormation deploys to strip the default security group's rules; CloudFormation reports its failures; it calls only the EC2 API and the VPC has no NAT |
| CKV_AWS_88 | `ReceiverInstance`, `ingest_mode=direct` only | Test-only direct mode exists to give the receiver a public address; inbound is one operator CIDR no broader than `/24`. The default `ssm` mode has no public IP |

### Low-severity inline markers

Inline `nosec` markers for Low-severity bandit rules carry reasons on the same line: B404/B603/B607 (subprocess with fixed argv lists, never `shell=True`), B311 (`random` used for synthetic test data), B406 (`xml.sax.saxutils.quoteattr` used for escaping only).

### cdk-nag ([`infra/daqiri_poc/nag_suppressions.py`](../../infra/daqiri_poc/nag_suppressions.py))

| Rule | Resource | Reason |
|---|---|---|
| AwsSolutions-IAM4 | `ReceiverRole` | `AmazonSSMManagedInstanceCore` is the AWS-maintained minimum policy for Session Manager, which replaces SSH and is the only operator and ingest path |
| AwsSolutions-IAM5 | `ReceiverRole` default policy, `<LandingBucket>/*` | Object keys are created at run time (`escalations/<run_id>/`, `models/<model_id>/`), so an object wildcard within the one bucket is required |
| AwsSolutions-EC29 | `ReceiverInstance` | Disposable PoC compute: no state on the instance, all data in S3 |

## Residual risks accepted for the PoC

Documented in the README and the [threat model](THREAT_MODEL.md). Each is a step for a production version.

| Risk | Why accepted | Production step |
|---|---|---|
| Ingest protocol has no message-level authentication or TLS | Default mode runs it only inside an IAM-authenticated, TLS-encrypted SSM session; direct mode is labeled test-only | Mutual TLS or signed frames on the ingest port |
| Model bundle sha256 is computed by the receiver and sent with the bundle | Catches corruption; write access to `models/` is limited to the instance role | Sign bundles at publish (asymmetric KMS key or AWS Signer) and verify at the edge |
| LLM labels retrain and promote the model automatically | Synthetic data; labels validated; held-out accuracy reported each cycle | Human review of labels, holdout accuracy gate before promotion, rollback |
| Buckets use SSE-S3, no Object Lock | Synthetic data | SSE-KMS with a customer managed key; Object Lock for regulated data |
| No AWS Budgets alarm for Bedrock or EC2 | Bounded calls per run; operator-attended demo | Budget and Bedrock invocation alarm |
| WAN path runs through an operator workstation | Test account has VPC Block Public Access in block-ingress mode | SSM session from the edge host with a scoped role, or Site-to-Site VPN or Direct Connect |
| Single instance, no auto-recovery (EC29) | PoC | Auto Scaling group of one, or a managed receiver |
| Node.js 20, which the CDK toolchain warns is end of life, was used for local synth | README requires Node.js 22 or 24 | Use Node.js 22 or 24 |

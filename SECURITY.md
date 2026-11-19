# Security

## Reporting a vulnerability

If you discover a potential security issue in this project, notify AWS Security through the [vulnerability reporting page](https://aws.amazon.com/security/vulnerability-reporting/). Do not create a public issue.

## Security notes for this sample

This is sample code for a proof of concept. Before using it beyond a sandbox account, read:

- [Threat model](docs/security/THREAT_MODEL.md), including the residual risks accepted for the PoC.
- [Findings and remediation](docs/security/FINDINGS_AND_REMEDIATION.md), including every scan suppression and its reason.
- The "Security posture" section of the [README](README.md).

The ingest frame protocol has no authentication of its own. Deploy with the default `ingest_mode=ssm` so the receiver is reachable only through an IAM-authenticated Session Manager session.

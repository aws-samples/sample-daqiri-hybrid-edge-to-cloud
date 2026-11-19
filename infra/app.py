#!/usr/bin/env python3
"""CDK app entrypoint for the DAQIRI hybrid PoC cloud-side infrastructure.

Every synth runs the cdk-nag AwsSolutions rule pack. Findings the stack accepts
for this PoC are suppressed in daqiri_poc/nag_suppressions.py, each with a
written reason; anything else fails the synth.
"""

import os

import aws_cdk as cdk
from cdk_nag import AwsSolutionsChecks

from daqiri_poc.daqiri_poc_stack import DaqiriPocStack
from daqiri_poc.nag_suppressions import apply_suppressions

app = cdk.App()

if app.node.try_get_context("allowed_ssh_cidr") is not None:
    raise SystemExit("allowed_ssh_cidr was renamed to allowed_ingest_cidr: it opens the "
                     "ingest port (ingest_mode=direct, test-only), not SSH")

stack = DaqiriPocStack(
    app,
    # Stack name: change it (-c stack_name=DaqiriPocStack2) to deploy a second copy
    # next to an existing one, for example in another Availability Zone.
    app.node.try_get_context("stack_name") or "DaqiriPocStack",
    # Operator CIDR for the TEST-ONLY ingest_mode=direct (opens the ingest port,
    # not SSH). Override via context:
    #   cdk deploy -c ingest_mode=direct -c allowed_ingest_cidr=203.0.113.5/32
    allowed_ingest_cidr=app.node.try_get_context("allowed_ingest_cidr"),
    # Receiver listen port for the WAN leg.
    receiver_port=int(app.node.try_get_context("receiver_port") or 9000),
    # Whether to launch the EC2 receiver now (costs money) or just the bucket/VPC.
    launch_receiver=(app.node.try_get_context("launch_receiver") or "true") == "true",
    # GPU instance type. g5.xlarge is the cheapest NVIDIA-GPU option for dev.
    instance_type=app.node.try_get_context("instance_type") or "g5.xlarge",
    # Zone for the single-AZ VPC and GPU instance (e.g. us-west-2b). GPU capacity
    # differs by zone; default is the Region's first zone.
    availability_zone=app.node.try_get_context("availability_zone"),
    # ssm (default): no inbound rule, no public IP, receiver on 127.0.0.1, edge
    # connects through an SSM port-forward. direct: port open to one operator /32.
    ingest_mode=app.node.try_get_context("ingest_mode") or "ssm",
    # The one Bedrock model the outer loop may invoke (must match cloud/reasoner.py).
    bedrock_model=app.node.try_get_context("bedrock_model")
    or "us.anthropic.claude-sonnet-5-5",
    env=cdk.Environment(
        account=os.environ.get("CDK_DEFAULT_ACCOUNT"),
        region=os.environ.get("CDK_DEFAULT_REGION", "us-west-2"),
    ),
    description="DAQIRI hybrid PoC: S3 landing zone, VPC + endpoints, scoped IAM, GPU receiver",
)

apply_suppressions(stack)
cdk.Aspects.of(app).add(AwsSolutionsChecks(verbose=True))

app.synth()

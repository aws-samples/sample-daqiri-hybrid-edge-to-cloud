"""cdk-nag AwsSolutions suppressions for the DAQIRI hybrid PoC.

Each entry is a finding this PoC accepts, with the reason. Everything not listed
here must pass, or the synth reports it as an error. Reviewed 4 November 2026
against cdk-nag 2.28.195 (AwsSolutions pack).
"""

from __future__ import annotations

import jsii
from aws_cdk import Aspects, CfnResource, IAspect, Stack
from cdk_nag import NagPackSuppression, NagSuppressions
from constructs import IConstruct


# CDK framework custom-resource providers (for example the one behind the
# @aws-cdk/aws-ec2:restrictDefaultSecurityGroup feature flag, which removes all
# rules from the VPC's default security group) synthesize as raw
# AWS::Lambda::Function resources this stack does not author.
_PROVIDER_LAMBDA_SKIPS = [
    {"id": "CKV_AWS_115", "comment": "CDK-managed custom-resource provider; runs only "
                                     "during CloudFormation deploys, no concurrency needed."},
    {"id": "CKV_AWS_116", "comment": "CDK-managed custom-resource provider; CloudFormation "
                                     "reports failures, so a DLQ adds nothing."},
    {"id": "CKV_AWS_117", "comment": "CDK-managed custom-resource provider; it calls only the "
                                     "EC2 API and the VPC has no NAT, so it runs outside it."},
]


@jsii.implements(IAspect)
class _CheckovSkipProviderLambdas:
    def visit(self, node: IConstruct) -> None:
        if (isinstance(node, CfnResource)
                and node.cfn_resource_type == "AWS::Lambda::Function"
                and "CustomResourceProvider" in node.node.path):
            node.add_metadata("checkov", {"skip": _PROVIDER_LAMBDA_SKIPS})


def apply_suppressions(stack: Stack) -> None:
    sid = stack.stack_name
    Aspects.of(stack).add(_CheckovSkipProviderLambdas())

    NagSuppressions.add_resource_suppressions_by_path(stack, f"/{sid}/ReceiverRole/Resource", [
        NagPackSuppression(
            id="AwsSolutions-IAM4",
            reason="AmazonSSMManagedInstanceCore is the AWS-maintained minimum policy for SSM "
                   "Session Manager, which replaces SSH and is the only operator and ingest path.",
            applies_to=["Policy::arn:<AWS::Partition>:iam::aws:policy/AmazonSSMManagedInstanceCore"],
        ),
    ])

    NagSuppressions.add_resource_suppressions_by_path(
        stack, f"/{sid}/ReceiverRole/DefaultPolicy/Resource", [
            NagPackSuppression(
                id="AwsSolutions-IAM5",
                reason="Object-level s3:PutObject and s3:GetObject on the one landing bucket. "
                       "Object keys are run IDs created at run time (escalations/<run_id>/, "
                       "models/<model_id>/), so a key wildcard under this bucket is required.",
                applies_to=["Resource::<LandingBucket23FE90FB.Arn>/*"],
            ),
        ])

    if stack.node.try_find_child("ReceiverInstance") is not None:
        NagSuppressions.add_resource_suppressions_by_path(
            stack, f"/{sid}/ReceiverInstance/Resource", [
                NagPackSuppression(
                    id="AwsSolutions-EC29",
                    reason="Disposable PoC compute: the instance holds no state (all data is in "
                           "S3) and is meant to be torn down with `cdk destroy` after a demo.",
                ),
            ])

"""DAQIRI hybrid PoC stack.

Provisions the cloud-facing half of the hybrid architecture:

  * A VPC with a public subnet and an S3 **gateway endpoint** so receiver-to-S3
    traffic stays on the AWS backbone (no NAT, no internet path for the PUTs).
  * An encrypted S3 landing bucket with all public access blocked and TLS
    enforced by bucket policy.
  * A least-privilege EC2 instance role: read/write only THIS bucket, invoke one
    Bedrock inference profile, and SSM for keyless shell access.
  * A security group with no inbound rules (ingest_mode=ssm, the default) or
    the receiver port from one operator CIDR (ingest_mode=direct); egress is
    HTTPS only.
  * A GPU EC2 instance (g5 by default) that bootstraps the receiver via
    user-data. Gated behind `launch_receiver` so you can stand up just the
    bucket/VPC cheaply while access review is pending.

Everything is scoped to a sandbox; see README security section. The receiver
EC2 is the only cost-bearing resource and is easy to tear down.
"""

from __future__ import annotations

import ipaddress

from aws_cdk import (
    Annotations,
    CfnOutput,
    Duration,
    RemovalPolicy,
    Stack,
    Tags,
)
from aws_cdk import aws_ec2 as ec2
from aws_cdk import aws_iam as iam
from aws_cdk import aws_kms as kms
from aws_cdk import aws_logs as logs
from aws_cdk import aws_s3 as s3
from constructs import Construct


VPC_CIDR = "10.0.0.0/16"
# ingest_mode=direct: the widest operator range the ingest port may be opened to.
MIN_INGEST_PREFIX = 24


def _validated_ingest_cidr(value: str | None) -> str:
    """Return a normalized IPv4 CIDR no broader than /MIN_INGEST_PREFIX, or raise."""
    if not value:
        raise ValueError(
            "ingest_mode=direct requires -c allowed_ingest_cidr=<your-ip>/32 "
            "(direct mode is test-only)"
        )
    try:
        net = ipaddress.IPv4Network(value, strict=False)
    except ValueError as exc:
        raise ValueError(f"allowed_ingest_cidr {value!r} is not an IPv4 CIDR") from exc
    if net.prefixlen < MIN_INGEST_PREFIX:
        raise ValueError(
            f"allowed_ingest_cidr {value!r} is broader than /{MIN_INGEST_PREFIX}; the "
            "unauthenticated ingest port is only opened to a specific operator range"
        )
    return str(net)


class DaqiriPocStack(Stack):
    def _bedrock_resources(self, profile_id: str) -> list[str]:
        """The inference profile plus the foundation models a US profile routes to."""
        foundation_id = profile_id.split(".", 1)[1] if profile_id.startswith("us.") else profile_id
        return [
            f"arn:{self.partition}:bedrock:{self.region}:{self.account}"
            f":inference-profile/{profile_id}",
            *[f"arn:{self.partition}:bedrock:{r}::foundation-model/{foundation_id}"
              for r in ("us-east-1", "us-east-2", "us-west-2")],
        ]

    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        *,
        allowed_ingest_cidr: str | None,
        receiver_port: int,
        launch_receiver: bool,
        instance_type: str,
        ingest_mode: str = "ssm",
        bedrock_model: str = "us.anthropic.claude-sonnet-5-5",
        availability_zone: str | None = None,
        **kwargs,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)

        Tags.of(self).add("project", "daqiri-hybrid-poc")

        # --- S3 landing zone -------------------------------------------------
        # Both buckets are versioned and RETAINED on stack delete, so data and
        # logs survive `cdk destroy` (README Cleanup empties them explicitly).
        # No auto_delete_objects: that adds a CDK-managed Lambda with delete
        # rights on the bucket, which this stack does not need.
        # Server access logs for the landing bucket go to their own bucket.
        access_logs = s3.Bucket(
            self,
            "AccessLogBucket",
            block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
            encryption=s3.BucketEncryption.S3_MANAGED,
            enforce_ssl=True,
            versioned=True,
            object_ownership=s3.ObjectOwnership.BUCKET_OWNER_PREFERRED,
            lifecycle_rules=[s3.LifecycleRule(
                expiration=Duration.days(90),
                noncurrent_version_expiration=Duration.days(30),
            )],
            removal_policy=RemovalPolicy.RETAIN,
        )
        # An access-log bucket cannot usefully log to itself (checkov CKV_AWS_18).
        access_logs.node.default_child.add_metadata("checkov", {"skip": [{
            "id": "CKV_AWS_18",
            "comment": "This is the server access log destination; logging it to "
                       "itself would recurse. Writes are by the S3 logging service.",
        }]})
        landing = s3.Bucket(
            self,
            "LandingBucket",
            bucket_name=None,  # let CDK generate a unique name
            block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
            encryption=s3.BucketEncryption.S3_MANAGED,
            enforce_ssl=True,  # adds aws:SecureTransport deny for non-TLS
            versioned=True,
            lifecycle_rules=[s3.LifecycleRule(
                noncurrent_version_expiration=Duration.days(30),
            )],
            server_access_logs_bucket=access_logs,
            server_access_logs_prefix="landing/",
            removal_policy=RemovalPolicy.RETAIN,
        )

        # --- Network ---------------------------------------------------------
        vpc = ec2.Vpc(
            self,
            "PocVpc",
            ip_addresses=ec2.IpAddresses.cidr(VPC_CIDR),  # CDK's default, made explicit
            # Single AZ: EFA/GDS are single-AZ anyway, and this is a PoC. GPU capacity
            # varies by zone, so -c availability_zone=<az> picks one explicitly;
            # without it CDK takes the first zone of the Region.
            **({"availability_zones": [availability_zone]} if availability_zone
               else {"max_azs": 1}),
            nat_gateways=0,  # no NAT; receiver sits in a public subnet
            subnet_configuration=[
                ec2.SubnetConfiguration(
                    name="public",
                    subnet_type=ec2.SubnetType.PUBLIC,
                    cidr_mask=24,
                )
            ],
        )
        # VPC flow logs (all traffic) to CloudWatch Logs, kept 30 days, encrypted
        # with a customer managed key (rotation on) that only CloudWatch Logs in
        # this account and Region may use, and only for this log group.
        flow_log_name = f"/daqiri-poc/{self.stack_name}/vpc-flow-logs"  # unique per stack
        flow_log_arn = (f"arn:{self.partition}:logs:{self.region}:{self.account}"
                        f":log-group:{flow_log_name}")
        flow_log_key = kms.Key(
            self, "FlowLogKey",
            description="DAQIRI PoC VPC flow log encryption",
            enable_key_rotation=True,
            removal_policy=RemovalPolicy.DESTROY,
            pending_window=Duration.days(7),
        )
        flow_log_key.add_to_resource_policy(iam.PolicyStatement(
            principals=[iam.ServicePrincipal(f"logs.{self.region}.amazonaws.com")],
            actions=["kms:Encrypt*", "kms:Decrypt*", "kms:ReEncrypt*",
                     "kms:GenerateDataKey*", "kms:Describe*"],
            resources=["*"],  # in a key policy, "*" means this key
            conditions={"ArnEquals": {
                "kms:EncryptionContext:aws:logs:arn": flow_log_arn}},
        ))
        flow_log_group = logs.LogGroup(
            self, "FlowLogs",
            log_group_name=flow_log_name,
            retention=logs.RetentionDays.ONE_MONTH,
            encryption_key=flow_log_key,
            removal_policy=RemovalPolicy.DESTROY,
        )
        vpc.add_flow_log(
            "VpcFlowLog",
            destination=ec2.FlowLogDestination.to_cloud_watch_logs(flow_log_group),
            traffic_type=ec2.FlowLogTrafficType.ALL,
        )
        # Keep S3 PUTs on the AWS backbone instead of over the internet gateway.
        s3_endpoint = vpc.add_gateway_endpoint(
            "S3Endpoint", service=ec2.GatewayVpcEndpointAwsService.S3
        )
        # Endpoint policy: from this VPC, S3 reaches only the landing bucket (by
        # principals in this account) and the AWS-owned buckets SSM Agent reads
        # (agent updates, SSM document modules, Distributor manifests, patch
        # baselines; see "SSM Agent communications with AWS managed S3 buckets"
        # in the Systems Manager User Guide). OS package repos are not listed:
        # nothing in this stack runs dnf. Add the Amazon Linux repo bucket here
        # if you enable OS patching.
        s3_endpoint.add_to_policy(iam.PolicyStatement(
            principals=[iam.AnyPrincipal()],
            actions=["s3:GetObject", "s3:PutObject", "s3:ListBucket"],
            resources=[landing.bucket_arn, landing.arn_for_objects("*")],
            conditions={"StringEquals": {"aws:PrincipalAccount": self.account}},
        ))
        s3_endpoint.add_to_policy(iam.PolicyStatement(
            principals=[iam.AnyPrincipal()],
            actions=["s3:GetObject"],
            resources=[f"arn:{self.partition}:s3:::{b}/*" for b in (
                f"amazon-ssm-{self.region}",
                f"aws-ssm-{self.region}",
                f"{self.region}-birdwatcher-prod",
                f"patch-baseline-snapshot-{self.region}",
            )],
        ))
        # This account blocks general internet egress, so SSM (operator access)
        # and Bedrock (the outer loop's Claude calls) are reached privately
        # through interface endpoints. HTTPS only, from inside the VPC only.
        endpoint_sg = ec2.SecurityGroup(
            self, "EndpointSg", vpc=vpc,
            description="Interface endpoints: HTTPS from inside the VPC only",
            allow_all_outbound=False,
        )
        endpoint_sg.add_ingress_rule(
            ec2.Peer.ipv4(VPC_CIDR), ec2.Port.tcp(443), "HTTPS from VPC"
        )
        endpoints = {}
        for name, svc in (
            ("Ssm", "ssm"),
            ("SsmMessages", "ssmmessages"),
            ("Ec2Messages", "ec2messages"),
            ("BedrockRuntime", "bedrock-runtime"),
        ):
            endpoints[name] = vpc.add_interface_endpoint(
                f"{name}Endpoint",
                service=ec2.InterfaceVpcEndpointAwsService(svc),
                private_dns_enabled=True,
                security_groups=[endpoint_sg],
                open=False,  # endpoint_sg already allows 443 from the VPC CIDR
            )
        # Bedrock endpoint policy: only InvokeModel on the one inference profile
        # (and the foundation models it routes to), only by principals in this
        # account. Matches the instance role's grant below.
        endpoints["BedrockRuntime"].add_to_policy(iam.PolicyStatement(
            principals=[iam.AnyPrincipal()],
            actions=["bedrock:InvokeModel"],
            resources=self._bedrock_resources(bedrock_model),
            conditions={"StringEquals": {"aws:PrincipalAccount": self.account}},
        ))

        sg = ec2.SecurityGroup(
            self,
            "ReceiverSg",
            vpc=vpc,
            description="DAQIRI PoC receiver: no inbound in ssm mode; HTTPS-only egress",
            allow_all_outbound=False,
        )
        # Egress: HTTPS only. Covers the interface endpoints (SSM, Bedrock) and the
        # S3 gateway endpoint; the instance needs nothing else.
        sg.add_egress_rule(ec2.Peer.any_ipv4(), ec2.Port.tcp(443), "HTTPS to AWS endpoints")
        # The WAN leg: the producer (the DGX Spark) connects to this port.
        # ingest_mode=ssm (default): the edge reaches the receiver only through an
        # SSM Session Manager port-forward (TLS, IAM-authenticated), so the security
        # group has NO inbound rule, the instance has no public IP, and the receiver
        # binds 127.0.0.1.
        # ingest_mode=direct is TEST ONLY and not for production: the ingest
        # protocol has no authentication and no TLS, so anything at the allowed
        # CIDR can write frames to the bucket and request the model bundle. It
        # fails closed: it needs one explicit operator CIDR no broader than /24.
        if ingest_mode not in ("ssm", "direct"):
            raise ValueError("ingest_mode must be 'ssm' or 'direct'")
        if launch_receiver and ingest_mode == "direct":
            cidr = _validated_ingest_cidr(allowed_ingest_cidr)
            Annotations.of(self).add_warning(
                "ingest_mode=direct is test-only: the ingest port has no TLS or "
                f"authentication and is reachable from {cidr}. Use ingest_mode=ssm "
                "for anything other than a short test."
            )
            sg.add_ingress_rule(
                ec2.Peer.ipv4(cidr),
                ec2.Port.tcp(receiver_port),
                "DAQIRI ingest, TEST ONLY (operator CIDR, no TLS or auth)",
            )
        # No SSH ingress: operator access is keyless via SSM Session Manager
        # (AmazonSSMManagedInstanceCore on the role below), so port 22 stays closed.

        # --- Least-privilege instance role ----------------------------------
        role = iam.Role(
            self,
            "ReceiverRole",
            assumed_by=iam.ServicePrincipal("ec2.amazonaws.com"),
            description="DAQIRI PoC receiver: landing bucket, one Bedrock model, SSM",
            managed_policies=[
                iam.ManagedPolicy.from_aws_managed_policy_name(
                    "AmazonSSMManagedInstanceCore"  # keyless shell via SSM
                )
            ],
        )
        # S3: exactly the calls the code makes (receiver put_object; outer loop
        # list_objects_v2 / get_object / put_object), on THIS bucket only.
        role.add_to_policy(
            iam.PolicyStatement(
                actions=["s3:PutObject", "s3:GetObject"],
                resources=[landing.arn_for_objects("*")],
            )
        )
        role.add_to_policy(
            iam.PolicyStatement(actions=["s3:ListBucket"], resources=[landing.bucket_arn])
        )
        # Bedrock: InvokeModel on the ONE model the outer loop's reasoner calls
        # (cloud/reasoner.py DEFAULT_CLAUDE_MODEL). A US cross-region inference
        # profile routes to the foundation model in us-east-1, us-east-2 or
        # us-west-2, so the profile and those three foundation-model ARNs are listed.
        role.add_to_policy(
            iam.PolicyStatement(
                actions=["bedrock:InvokeModel"],
                resources=self._bedrock_resources(bedrock_model),
            )
        )

        CfnOutput(self, "LandingBucketName", value=landing.bucket_name)
        CfnOutput(self, "ReceiverPort", value=str(receiver_port))

        if not launch_receiver:
            CfnOutput(
                self,
                "ReceiverStatus",
                value="not launched (launch_receiver=false) -- bucket + VPC only",
            )
            return

        # --- GPU receiver + outer-loop EC2 ----------------------------------
        # AWS Deep Learning AMI (PyTorch, NVIDIA driver, Amazon Linux 2023):
        # torch, numpy and boto3 come preinstalled, which matters because this
        # account has no general internet egress (no pip). The g5's GPU runs the
        # outer loop's retrain. Code arrives as a bundle in the landing bucket
        # and is started over SSM by scripts/ec2_bootstrap.sh.
        user_data = ec2.UserData.for_linux()
        user_data.add_commands(
            "mkdir -p /opt/daqiri-poc /var/log/daqiri-poc",
            f"echo 'DAQIRI PoC host ready; receiver port {receiver_port}' "
            "> /opt/daqiri-poc/READY",
        )
        dlami = ec2.MachineImage.from_ssm_parameter(
            "/aws/service/deeplearning/ami/x86_64/"
            "oss-nvidia-driver-gpu-pytorch-2.14-amazon-linux-2023/latest/ami-id",
            os=ec2.OperatingSystemType.LINUX,
        )

        instance = ec2.Instance(
            self,
            "ReceiverInstance",
            vpc=vpc,
            vpc_subnets=ec2.SubnetSelection(subnet_type=ec2.SubnetType.PUBLIC),
            instance_type=ec2.InstanceType(instance_type),
            machine_image=dlami,
            security_group=sg,
            role=role,
            user_data=user_data,
            require_imdsv2=True,
            detailed_monitoring=True,
            # ssm mode needs no public IP: SSM, Bedrock and S3 are all reached
            # through VPC endpoints.
            associate_public_ip_address=(ingest_mode == "direct"),
            block_devices=[
                ec2.BlockDevice(
                    device_name="/dev/xvda",
                    volume=ec2.BlockDeviceVolume.ebs(
                        150, encrypted=True, delete_on_termination=True,
                        volume_type=ec2.EbsDeviceVolumeType.GP3,
                    ),
                )
            ],
        )
        instance.apply_removal_policy(RemovalPolicy.DESTROY)

        CfnOutput(self, "ReceiverInstanceId", value=instance.instance_id)
        CfnOutput(self, "IngestMode", value=ingest_mode)
        if ingest_mode == "direct":
            CfnOutput(self, "ReceiverPublicIp", value=instance.instance_public_ip)
            # Test-only direct mode exists to give the receiver a public address;
            # the security group limits it to one operator CIDR (checkov CKV_AWS_88).
            instance.node.default_child.add_metadata("checkov", {"skip": [{
                "id": "CKV_AWS_88",
                "comment": "ingest_mode=direct is opt-in, test-only and needs a public IP; "
                           "inbound is limited to one operator CIDR no broader than /24. "
                           "The default ingest_mode=ssm has no public IP.",
            }]})
        CfnOutput(
            self,
            "ReceiverConnectHint",
            value=f"aws ssm start-session --target {instance.instance_id}",
        )

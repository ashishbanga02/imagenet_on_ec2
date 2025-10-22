#!/bin/bash
# ========================================================
# Full one-command workflow: spot launch + FSx + ImageNet + DDP
# ========================================================

set -e
set -o pipefail

# ---------------- CONFIG ----------------
REGION="us-east-1"
INSTANCE_TYPE="g4dn.xlarge"
AMI_ID="ami-0c4dcb9e8b1b3c3e0"  # DLAMI
KEY_NAME="your-key-pair"
SECURITY_GROUP="sg-xxxxxxxx"
SUBNET_ID="subnet-xxxxxxxx"

FSX_NAME="imagenet-ddp-fsx"
FSX_STORAGE_GB=200
DATA_PATH="/mnt/imagenet"

N_NODES=8
DDP_SCRIPT="train_imagenet_ddp_amp_ckpt.py"
SAVE_DIR="/home/ubuntu/checkpoints"
MASTER_NODE_INDEX=0
MASTER_PORT=12345
S3_BUCKET="your-s3-bucket"
S3_PREFIX="imagenet/resnet50-run"

KAGGLE_DATASET="imsparsh/imagenet-1k"

# ---------------- 1️⃣ Launch Spot Instances ----------------
echo "[1] Launching $N_NODES spot instances..."
INSTANCE_IDS=()
for i in $(seq 1 $N_NODES); do
    RES=$(aws ec2 request-spot-instances \
        --spot-price "0.50" \
        --instance-count 1 \
        --launch-specification "{
            \"ImageId\":\"$AMI_ID\",
            \"InstanceType\":\"$INSTANCE_TYPE\",
            \"KeyName\":\"$KEY_NAME\",
            \"SecurityGroupIds\":[\"$SECURITY_GROUP\"],
            \"SubnetId\":\"$SUBNET_ID\"}" \
        --query 'SpotInstanceRequests[0].SpotInstanceRequestId' --output text)
    echo "Spot request $RES submitted"
done

echo "[2] Waiting for instances to be running..."
aws ec2 wait instance-running --instance-ids $(aws ec2 describe-instances --filters "Name=instance-state-name,Values=pending,running" --query 'Reservations[*].Instances[*].InstanceId' --output text)

# Get private IPs
PRIVATE_IPS=($(aws ec2 describe-instances --filters "Name=instance-type,Values=$INSTANCE_TYPE" "Name=instance-state-name,Values=running" --query 'Reservations[*].Instances[*].PrivateIpAddress' --output text))
MASTER_ADDR=${PRIVATE_IPS[$MASTER_NODE_INDEX]}
echo "[INFO] Master node: $MASTER_ADDR"

# ---------------- 2️⃣ Create FSx Lustre ----------------
echo "[3] Creating FSx Lustre..."
FSX_ID=$(aws fsx create-file-system \
    --file-system-type LUSTRE \
    --storage-capacity $FSX_STORAGE_GB \
    --subnet-id $SUBNET_ID \
    --security-group-ids $SECURITY_GROUP \
    --lustre-configuration DeploymentType=SINGLE_AZ_1,PerUnitThroughput=200 \
    --tags Key=Name,Value=$FSX_NAME \
    --region $REGION \
    --query 'FileSystem.FileSystemId' --output text)
aws fsx wait file-system-available --file-system-ids $FSX_ID --region $REGION
FSX_DNS=$(aws fsx describe-file-systems --file-system-ids $FSX_ID --region $REGION --query "FileSystems[0].LustreConfiguration.MountName" --output text)
FSX_DNS="${FSX_DNS}.fsx.${REGION}.amazonaws.com"

# ---------------- 3️⃣ Mount FSx on all nodes ----------------
echo "[4] Mounting FSx Lustre on all nodes..."
for NODE_IP in "${PRIVATE_IPS[@]}"; do
    ssh ubuntu@$NODE_IP "sudo mkdir -p $DATA_PATH && \
                         sudo mount -t lustre ${FSX_DNS}@tcp:/$FSX_NAME $DATA_PATH && \
                         sudo chown -R ubuntu:ubuntu $DATA_PATH"
done

# ---------------- 4️⃣ Setup passwordless SSH ----------------
echo "[5] Setting up passwordless SSH..."
for NODE_IP in "${PRIVATE_IPS[@]}"; do
    ssh-copy-id -i ~/.ssh/id_rsa.pub ubuntu@$NODE_IP
done

# ---------------- 5️⃣ Deploy DDP script and Kaggle token ----------------
echo "[6] Deploying DDP script and Kaggle API key..."
for NODE_IP in "${PRIVATE_IPS[@]}"; do
    scp $DDP_SCRIPT ubuntu@$NODE_IP:$DDP_SCRIPT
    scp ~/.kaggle/kaggle.json ubuntu@$NODE_IP:~/.kaggle/kaggle.json
done

# ---------------- 6️⃣ Download ImageNet from Kaggle ----------------
echo "[7] Downloading ImageNet on master node..."
ssh ubuntu@$MASTER_ADDR "mkdir -p $DATA_PATH/tmp && \
    kaggle datasets download -d $KAGGLE_DATASET -p $DATA_PATH/tmp --unzip && \
    mkdir -p $DATA_PATH/train $DATA_PATH/val && \
    cp -r $DATA_PATH/tmp/train/* $DATA_PATH/train/ && cp -r $DATA_PATH/tmp/val/* $DATA_PATH/val/ && \
    chmod -R ubuntu:ubuntu $DATA_PATH"

# ---------------- 7️⃣ Launch DDP training on all nodes ----------------
echo "[8] Launching DDP training on all nodes..."
for i in $(seq 0 $(($N_NODES-1))); do
    NODE_IP=${PRIVATE_IPS[$i]}
    NODE_RANK=$i
    ssh ubuntu@$NODE_IP "export MASTER_ADDR=$MASTER_ADDR; export MASTER_PORT=$MASTER_PORT; export WORLD_SIZE=$N_NODES; export RANK=$NODE_RANK; \
        nohup python3 -m torch.distributed.run --nnodes=$N_NODES --nproc_per_node=1 --node_rank=$NODE_RANK \
        --master_addr=\$MASTER_ADDR --master_port=\$MASTER_PORT $DDP_SCRIPT \
        --data $DATA_PATH --epochs 90 --batch-size 128 --workers 8 \
        --save-dir $SAVE_DIR --save-interval-steps 2000 \
        --s3-bucket $S3_BUCKET --s3-prefix $S3_PREFIX > ddp_node_${NODE_RANK}.log 2>&1 &"
done

echo "[✅] All nodes launched DDP training. Logs: ddp_node_<rank>.log on each node."


# How to Use

# Update AWS / FSx / DDP config variables at the top of the script.

# Make script executable:

# chmod +x full_ddp_setup_and_launch.sh


# Run from your local machine or master node:

# ./full_ddp_setup_and_launch.sh


# ✅ This script will handle everything:

# Launch spot instances

# Create FSx Lustre + mount on all nodes

# Passwordless SSH

# Kaggle ImageNet download

# Deploy DDP script

# Start distributed training

# After running, all 8 nodes will be training ResNet50 on ImageNet-1K, using FSx Lustre for shared dataset, with mixed precision and checkpointing to S3.
# 🚀 Server / Cloud VM Deployment Runbook

> **Target:** Any Linux Server / Cloud VM (e.g., Ubuntu 22.04 / 24.04 LTS, 2 vCPU, 4GB RAM)
> **Inference Engine:** 100% Local ONNX Runtime (`CPUExecutionProvider`) — Zero Cloud API dependencies, zero external network calls.

---

## 📋 Option 1: Automated Setup (Recommended)

SSH into your server and run:

```bash
# 1. Update system & install dependencies
sudo apt-get update -y
sudo apt-get install -y python3-pip python3-venv git libgl1 libglib2.0-0 curl

# 2. Clone the repository
git clone https://github.com/Gowda1007/spoofgate.git
cd spoofgate

# 3. Setup Virtual Environment
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# 4. Download Open-Source Vision Models (YuNet + SFace)
python3 download_models.py

# 5. Start SpoofGate in background on port 8000
nohup uvicorn app.main:app --host 0.0.0.0 --port 8000 > app.log 2>&1 &
echo "SpoofGate running successfully on port 8000!"
```

---

## 🐳 Option 2: Hardened Docker Deployment

```bash
git clone https://github.com/Gowda1007/spoofgate.git
cd spoofgate
docker build -t spoofgate-backend .
docker run -d -p 8000:8000 --restart always --name spoofgate spoofgate-backend
```

---

## 🔒 Production Security Hardening

### 1. Zero External API Keys / Cloud Dependencies
SpoofGate executes 100% locally on-device. No cloud credentials, secret keys, or external roles are needed. All face detection, cancelable biometric embeddings, and presentation attack detection (PAD) run via ONNX Runtime on CPU.

### 2. HTTPS Reverse Proxy (Nginx)
Web browsers strictly require HTTPS to stream webcams. Run behind an Nginx reverse proxy with SSL:
```nginx
server {
    listen 443 ssl http2;
    server_name gate.yourcampus.edu;

    ssl_certificate /etc/letsencrypt/live/gate.yourcampus.edu/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/gate.yourcampus.edu/privkey.pem;

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
    }
}
```

---

## 🌐 Connecting Kiosks to EC2 with HTTPS

> **Important:** Web browsers strictly block webcam streams over raw HTTP (e.g., `http://ec2-xx-xx-xx-xx.compute.amazonaws.com:8000`).

To enable HTTPS in 10 seconds on the EC2 instance:
```bash
# Install and run cloudflared tunnel
curl -L --output cloudflared.deb https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64.deb
sudo dpkg -i cloudflared.deb
cloudflared tunnel --url http://localhost:8000
```
It will output an official public link:
`https://your-tunnel-name.trycloudflare.com`

Share that HTTPS link with judges and teammates—the webcam and all API endpoints work instantly!

# Deploy ke VPS Ubuntu

Panduan ini diasumsikan untuk VPS Ubuntu 22.04/24.04 dengan akses `sudo`.

## 1. Install paket sistem

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip nginx
```

## 2. Upload project ke VPS

Simpan project ini di:

```bash
/opt/stunting-api
```

Contoh dari komputer lokal:

```bash
scp -r stunting-api user@VPS_IP:/tmp/stunting-api
ssh user@VPS_IP
sudo mv /tmp/stunting-api /opt/stunting-api
sudo chown -R www-data:www-data /opt/stunting-api
```

Pastikan file model ini ada:

```bash
/opt/stunting-api/models/best_model_random_forest.joblib
```

## 3. Install dependency aplikasi

```bash
cd /opt/stunting-api
chmod +x deploy/install_app.sh
sudo -u www-data APP_DIR=/opt/stunting-api ./deploy/install_app.sh
```

## 4. Pasang service systemd

```bash
sudo cp deploy/stunting-api.service /etc/systemd/system/stunting-api.service
sudo systemctl daemon-reload
sudo systemctl enable stunting-api
sudo systemctl start stunting-api
sudo systemctl status stunting-api
```

## 5. Pasang reverse proxy Nginx

```bash
sudo cp deploy/nginx-stunting-api.conf /etc/nginx/sites-available/stunting-api
sudo ln -sf /etc/nginx/sites-available/stunting-api /etc/nginx/sites-enabled/stunting-api
sudo rm -f /etc/nginx/sites-enabled/default
sudo nginx -t
sudo systemctl restart nginx
```

## 6. Buka firewall

Jika `ufw` aktif:

```bash
sudo ufw allow OpenSSH
sudo ufw allow 'Nginx Full'
sudo ufw enable
```

## 7. Verifikasi

Dari VPS:

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1/health
```

Dari luar VPS:

```bash
curl http://VPS_IP/health
```

## 8. Lihat log bila gagal

```bash
sudo journalctl -u stunting-api -n 100 --no-pager
sudo tail -n 100 /var/log/nginx/error.log
```

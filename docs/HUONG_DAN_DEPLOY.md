# Đưa ứng dụng lên GitHub và Render

Mở PowerShell trong thư mục dự án. Các lệnh dưới đây dùng Git for Windows;
nếu `git` không được nhận, thay `git` bằng `& 'C:\Program Files\Git\cmd\git.exe'`.

1. Kiểm tra thay đổi và remote:

```powershell
git status
git remote -v
```

2. Kiểm tra danh sách file trước khi commit. Không thêm dataset, secrets hoặc
checkpoint `.pt`; `deploy/model/best.onnx` là model được chủ ý đóng gói.

```powershell
git add -A
git status
git diff --cached --stat
git commit -m "Prepare production deployment"
git push -u origin main
```

Nếu Git yêu cầu đăng nhập GitHub, hoàn tất đăng nhập trên trình duyệt. Nếu remote
chưa được thiết lập, chạy `git remote add origin https://github.com/dtc235200101-source/tomato-leaf-detector.git` trước khi push.

3. Vào https://dashboard.render.com, đăng nhập, chọn **New → Blueprint**, kết nối
GitHub, chọn repository `tomato-leaf-detector` và xác nhận tạo service từ
`render.yaml`. Render build Dockerfile và cấp một URL HTTPS.

4. Mở URL đó, rồi mở `/api/health` và `/api/models`. Kiểm tra model có
`available: true`, thử tải ảnh và thử camera. Camera cần quyền trình duyệt và HTTPS.
Nếu build lỗi, mở tab Logs trên Render để xem lỗi cụ thể.

Frontend và API dùng cùng domain nên không cần đặt `VITE_API_BASE_URL`. Nếu tách
frontend riêng, đặt biến này lúc build thành URL HTTPS của backend và cấu hình
`TDET_CORS_ORIGINS` trên backend thành JSON array các origin được phép, ví dụ
`["https://example.com"]`. Không thêm dấu `/` cuối origin.

Dataset ảnh không nằm trong Docker image: trang dataset có thể hiển thị thống kê
nhưng không xem được ảnh gốc online. Upload ảnh và webcam gửi dữ liệu đến server.
Model ONNX được đưa vào repository; xác nhận quyền chia sẻ model trước khi công khai.

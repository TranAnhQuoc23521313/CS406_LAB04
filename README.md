# DEMO Bài thực hành số 4:
* Họ tên: Trần Anh Quốc
* MSSV: 23521313

## Cách cài đặt:

### Yêu cầu chung:
* Phiên bản: Python 3.11.9.
* Nên cài đặt môi trường ảo với phiên bản python như trên để có trải nghiệm tốt nhất tránh các lỗi.
* Đảm bảo cấu trúc thư mục:
```
Saved_trained_model/
    mobilenetv2/
        mobilenetv2.weights.h5
    resnet50/
        resnet50.weights.h5
    vgg16/
        vgg16.weights.h5
app.py
```

Sử dụng github để pull folder Save_trained_model:
``` https://github.com/TranAnhQuoc23521313/CS406_LAB04.git ```

### Cài đặt:

* Cài đặt các thư viện cần thiết:
```bash
pip install tensorflow 
pip install streamlit
pip install numpy
pip install pandas
pip install PILLOW
pip install matplotlib
```
và các thư viện khác nếu có lỗi liên quan đến thư viện

* Sau khi đảm bảo đã cài đặt các thư viện cần thiết và đảm bảo cấu trúc thư mục, sử dụng lệnh:

```bash
streamlit run app.py
```

Sau đó sẽ tự động mở trang web được deploy bằng streamlit.
Các sử dụng: 
- Sau khi hiện lên giao diện cần chờ khoảng 30s đến 1 phút để cho hệ thống load các mô hình
- Sau khi load xong thì sẽ có 1 chỗ đến upload các ảnh cần kiểm thử, sẽ hiện cửa sổ thư mục để lựa chọn ( sử dụng ảnh trong folder seg_test để kiểm thử) và chờ 1 chút
- Sau khi đã chọn ảnh xong, bấm nút ```Chạy so sánh dự đoán``` và chờ khoảng 30s đến 1 phút để hiện đầy đủ bảng so sánh.

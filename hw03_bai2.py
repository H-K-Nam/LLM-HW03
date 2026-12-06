import re

s = 'Hello from shubhamg199630@gmail.com to priya@yahoo.com     about the meeting @2PM'
emails = re.findall(r'[\w.-]+@[\w.-]+\.\w+', s)

print("Chuỗi đầu vào:", s)
print("Các email trích xuất được:", emails)

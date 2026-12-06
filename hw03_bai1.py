import re

s = 'My 2 favourite numbers are 8 and 25. My mobile is 0912203062'
numbers = re.findall(r'\d+', s)

print("Chuỗi đầu vào:", s)
print("Các số trích xuất được:", numbers)

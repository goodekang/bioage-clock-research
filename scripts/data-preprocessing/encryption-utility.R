# 修复后的加密函数 - 使用异或运算
encrypt_file <- function(input_path, output_path, password) {
  # 读取文件原始字节
  file_con <- file(input_path, "rb")
  data <- readBin(file_con, "raw", n = file.size(input_path))
  close(file_con)
  
  # 将密码转换为原始字节序列
  password_bytes <- charToRaw(password)
  password_len <- length(password_bytes)
  
  # 使用异或运算加密
  encrypted_data <- data  # 保持raw类型
  for (i in 1:length(data)) {
    key_index <- ((i - 1) %% password_len) + 1
    # 先异或运算，再转换回raw类型
    encrypted_data[i] <- as.raw(bitwXor(as.integer(data[i]), as.integer(password_bytes[key_index])))
  }
  
  # 写入加密文件
  out_con <- file(output_path, "wb")
  writeBin(encrypted_data, out_con)
  close(out_con)
  
  cat("文件加密完成！\n")
  cat("原始文件: ", input_path, "\n")
  cat("加密文件: ", output_path, "\n")
}

# 修复后的解密函数 - 与加密使用相同的异或运算
decrypt_file <- function(encrypted_path, output_path, password) {
  # 读取加密文件
  file_con <- file(encrypted_path, "rb")
  encrypted_data <- readBin(file_con, "raw", n = file.size(encrypted_path))
  close(file_con)
  
  # 将密码转换为原始字节序列
  password_bytes <- charToRaw(password)
  password_len <- length(password_bytes)
  
  # 解密
  decrypted_data <- encrypted_data  # 保持raw类型
  for (i in 1:length(encrypted_data)) {
    key_index <- ((i - 1) %% password_len) + 1
    # 先异或运算，再转换回raw类型
    decrypted_data[i] <- as.raw(bitwXor(as.integer(encrypted_data[i]), as.integer(password_bytes[key_index])))
  }
  
  # 写入解密文件
  out_con <- file(output_path, "wb")
  writeBin(decrypted_data, out_con)
  close(out_con)
  
  cat("文件解密完成！\n")
  cat("加密文件: ", encrypted_path, "\n")
  cat("解密文件: ", output_path, "\n")
}

# 使用示例
input_file <- "D:/闲鱼/2025.6.28xianyu/R体检分析/四种建模方法衰老时钟/data1000_异常值后.csv"
encrypted_file <- "D:/闲鱼/2025.6.28xianyu/R体检分析/四种建模方法衰老时钟/data_encrypted.bin"
password <- "your_secure_password"  # 请更换为您自己的密码

# 执行加密
encrypt_file(input_file, encrypted_file, password)

# 解密时使用（取消注释）
decrypt_file(encrypted_file, "D:/闲鱼/2025.6.28xianyu/R体检分析/四种建模方法衰老时钟/data_decrypted.csv", password)

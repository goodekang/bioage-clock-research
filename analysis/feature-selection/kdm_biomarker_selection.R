# =============================================================================
# KDM生物标志物筛选与相关性分析脚本
# 作者: 生物年龄时钟项目组
# 日期: 2025年
# 功能: 1. 生物指标与CA相关性分析（男、女、全人群）
#       2. 生成相关性参数总表
#       3. 绘制生物指标间相关性矩阵图（共线性分析）
# =============================================================================

# 清空环境
rm(list = ls())

# 加载必要的包
library(dplyr)
library(tidyr)  # for pivot_longer
library(corrplot)
library(ggplot2)
library(reshape2)
library(RColorBrewer)
library(pheatmap)
library(car)  # for VIF calculation
library(openxlsx)
library(gridExtra)

# 加载生物标志物缩写映射函数
source("config/biomarker_abbreviations_mapping.R")

# 设置工作目录
setwd("/mnt/e/examination")

# 创建输出目录
dir.create("results/tables/feature-selection", recursive = TRUE, showWarnings = FALSE)
dir.create("results/figures/feature-selection", recursive = TRUE, showWarnings = FALSE)

# =============================================================================
# 1. 数据读取和预处理
# =============================================================================

cat("正在读取数据...\n")
# 读取数据
data <- read.csv("data/processed/data_imputed.csv", stringsAsFactors = FALSE)

# 定义生物标志物列名（基于实际数据列名）
# 血液指标（16项）
blood_markers <- c(
  "albumin",                    # 白蛋白
  "glutamic.pyruvic.transamise", # ALT (丙氨酸转氨酶)
  "total.bilirubin",            # AST的替代指标（总胆红素）
  "glutamyl.transpeptidase",    # GGT (谷氨酰转肽酶)
  "creatinine",                 # 肌酐
  "Cystatin.C",                # 胱抑素C
  "Urate",                     # 尿酸
  "triglycerides",             # 甘油三酯
  "total.cholesterol",         # 总胆固醇
  "high.density.lipoprotein",  # HDL-C
  "low.density.lipoprotein",   # LDL-C
  "fasting.blood.glucose",     # 空腹血糖
  "glycosylated.hemoglobin",   # 糖化血红蛋白
  "hemoglobin",               # 血红蛋白
  "white.blood.cell.count",   # 白细胞计数
  "red.blood.cell.count"      # 红细胞计数
)

# 身体测量指标（9项）
physical_markers <- c(
  "systolic.blood.pressure",   # 收缩压
  "diastolic.blood.pressure", # 舒张压
  "weight",                   # 体重
  "BMI",                     # 体重指数
  "waist.circumference"      # 腰围
  # 注意：数据中缺少心率、臀围、腰臀比、FEV1等指标
)

# 合并所有生物标志物
all_biomarkers <- c(blood_markers, physical_markers)

# 过滤存在于数据中的生物标志物
available_biomarkers <- all_biomarkers[all_biomarkers %in% names(data)]

cat(sprintf("数据维度: %d 行 × %d 列\n", nrow(data), ncol(data)))
cat(sprintf("可用生物标志物数量: %d/%d\n", length(available_biomarkers), length(all_biomarkers)))
cat("可用生物标志物:", paste(available_biomarkers, collapse = ", "), "\n\n")

# 准备分析数据
analysis_data <- data[, c("CA", "Sex", available_biomarkers)]
analysis_data$Sex <- factor(analysis_data$Sex, levels = c(0, 1), labels = c("Female", "Male"))

# =============================================================================
# 2. 相关性分析函数
# =============================================================================

# 计算相关性和显著性的函数
calculate_correlation <- function(data, biomarkers, group_name) {
  results <- data.frame(
    Biomarker = biomarkers,
    Group = group_name,
    N = integer(length(biomarkers)),
    Correlation = numeric(length(biomarkers)),
    P_value = numeric(length(biomarkers)),
    Significance = character(length(biomarkers)),
    Meet_Threshold = logical(length(biomarkers)),
    stringsAsFactors = FALSE
  )
  
  for (i in seq_along(biomarkers)) {
    marker <- biomarkers[i]
    
    # 移除缺失值
    complete_cases <- complete.cases(data[, c("CA", marker)])
    subset_data <- data[complete_cases, ]
    
    if (nrow(subset_data) > 10) {  # 至少需要10个观测值
      cor_test <- cor.test(subset_data$CA, subset_data[[marker]], method = "pearson")
      
      results$N[i] <- nrow(subset_data)
      results$Correlation[i] <- cor_test$estimate
      results$P_value[i] <- cor_test$p.value
      
      # 显著性标记
      if (cor_test$p.value < 0.001) {
        results$Significance[i] <- "***"
      } else if (cor_test$p.value < 0.01) {
        results$Significance[i] <- "**"
      } else if (cor_test$p.value < 0.05) {
        results$Significance[i] <- "*"
      } else {
        results$Significance[i] <- ""
      }
      
      # 判断是否满足KDM阈值 (|r| > 0.1, p < 0.05)
      results$Meet_Threshold[i] <- abs(results$Correlation[i]) > 0.1 & results$P_value[i] < 0.05
      
    } else {
      results$N[i] <- nrow(subset_data)
      results$Correlation[i] <- NA
      results$P_value[i] <- NA
      results$Significance[i] <- ""
      results$Meet_Threshold[i] <- FALSE
    }
  }
  
  return(results)
}

# =============================================================================
# 3. 分组相关性分析
# =============================================================================

cat("正在进行相关性分析...\n")

# 全人群分析
cat("  - 全人群分析\n")
all_correlation <- calculate_correlation(analysis_data, available_biomarkers, "All")

# 男性分析
cat("  - 男性分析\n")
male_data <- analysis_data[analysis_data$Sex == "Male", ]
male_correlation <- calculate_correlation(male_data, available_biomarkers, "Male")

# 女性分析
cat("  - 女性分析\n")
female_data <- analysis_data[analysis_data$Sex == "Female", ]
female_correlation <- calculate_correlation(female_data, available_biomarkers, "Female")

# 合并结果
correlation_results <- rbind(all_correlation, male_correlation, female_correlation)

# =============================================================================
# 4. VIF分析（共线性检验）
# =============================================================================

cat("正在进行VIF分析...\n")

# 计算VIF的函数
calculate_vif <- function(data, biomarkers) {
  # 创建完整案例的数据
  complete_data <- data[, c("CA", biomarkers)]
  complete_data <- complete_data[complete.cases(complete_data), ]
  
  if (nrow(complete_data) > length(biomarkers) + 1) {
    # 构建线性模型
    formula_str <- paste("CA ~", paste(biomarkers, collapse = " + "))
    model <- lm(as.formula(formula_str), data = complete_data)
    
    # 计算VIF
    vif_values <- vif(model)
    
    vif_df <- data.frame(
      Biomarker = names(vif_values),
      VIF = as.numeric(vif_values),
      Meet_VIF_Threshold = as.numeric(vif_values) < 2.0,
      stringsAsFactors = FALSE
    )
    
    return(vif_df)
  } else {
    # 数据不足的情况
    return(data.frame(
      Biomarker = biomarkers,
      VIF = rep(NA, length(biomarkers)),
      Meet_VIF_Threshold = rep(FALSE, length(biomarkers)),
      stringsAsFactors = FALSE
    ))
  }
}

# 为每个组计算VIF
vif_all <- calculate_vif(analysis_data, available_biomarkers)
vif_all$Group <- "All"

vif_male <- calculate_vif(male_data, available_biomarkers)
vif_male$Group <- "Male"

vif_female <- calculate_vif(female_data, available_biomarkers)
vif_female$Group <- "Female"

vif_results <- rbind(vif_all, vif_male, vif_female)

# =============================================================================
# 5. 生成综合参数表
# =============================================================================

cat("正在生成综合参数表...\n")

# 合并相关性和VIF结果
comprehensive_results <- merge(
  correlation_results, 
  vif_results[, c("Biomarker", "Group", "VIF", "Meet_VIF_Threshold")],
  by = c("Biomarker", "Group"),
  all.x = TRUE
)

# 添加最终筛选结果
comprehensive_results$Final_Selection <- 
  comprehensive_results$Meet_Threshold & 
  (comprehensive_results$Meet_VIF_Threshold | is.na(comprehensive_results$Meet_VIF_Threshold))

# 重新排列列
comprehensive_results <- comprehensive_results[, c(
  "Biomarker", "Group", "N", "Correlation", "P_value", "Significance",
  "VIF", "Meet_Threshold", "Meet_VIF_Threshold", "Final_Selection"
)]

# 按组和相关性强度排序
comprehensive_results <- comprehensive_results[order(
  comprehensive_results$Group,
  -abs(comprehensive_results$Correlation)
), ]

# =============================================================================
# 6. 生物标志物间相关性矩阵
# =============================================================================

cat("正在计算生物标志物间相关性矩阵...\n")

# 创建相关性矩阵
biomarker_data <- analysis_data[, available_biomarkers]
biomarker_data <- biomarker_data[complete.cases(biomarker_data), ]

correlation_matrix <- cor(biomarker_data, use = "complete.obs", method = "pearson")

# 计算相关性的p值矩阵
cor_p_matrix <- matrix(NA, nrow = ncol(biomarker_data), ncol = ncol(biomarker_data))
rownames(cor_p_matrix) <- colnames(cor_p_matrix) <- colnames(biomarker_data)

for (i in 1:ncol(biomarker_data)) {
  for (j in 1:ncol(biomarker_data)) {
    if (i != j) {
      test_result <- cor.test(biomarker_data[, i], biomarker_data[, j])
      cor_p_matrix[i, j] <- test_result$p.value
    } else {
      cor_p_matrix[i, j] <- 0
    }
  }
}

# =============================================================================
# 7. 保存表格结果
# =============================================================================

cat("正在保存表格结果...\n")

# 保存综合结果表
write.xlsx(comprehensive_results, 
          "results/tables/feature-selection/kdm_biomarker_correlation_analysis.xlsx",
          sheetName = "Correlation_Analysis", 
          row.names = FALSE)

# 保存相关性矩阵
write.xlsx(list(
  "Correlation_Matrix" = correlation_matrix,
  "P_Value_Matrix" = cor_p_matrix
), "results/tables/feature-selection/kdm_biomarker_correlation_matrix.xlsx")

# 创建汇总统计表
summary_stats <- comprehensive_results %>%
  group_by(Group) %>%
  summarise(
    Total_Biomarkers = n(),
    Meet_Correlation_Threshold = sum(Meet_Threshold, na.rm = TRUE),
    Meet_VIF_Threshold = sum(Meet_VIF_Threshold, na.rm = TRUE),
    Final_Selected = sum(Final_Selection, na.rm = TRUE),
    Mean_Correlation = mean(abs(Correlation), na.rm = TRUE),
    Mean_VIF = mean(VIF, na.rm = TRUE)
  )

write.xlsx(summary_stats, 
          "results/tables/feature-selection/kdm_biomarker_selection_summary.xlsx",
          row.names = FALSE)

# =============================================================================
# 8. 绘制美观的图表
# =============================================================================

cat("正在绘制图表...\n")

# 8.1 相关性条形图
correlation_plot_data <- comprehensive_results %>%
  filter(Group %in% c("All", "Male", "Female")) %>%
  mutate(
    Correlation_Abs = abs(Correlation),
    Direction = ifelse(Correlation > 0, "Positive", "Negative"),
    Biomarker_Short = apply_abbreviations(Biomarker)
  )

p1 <- ggplot(correlation_plot_data, aes(x = reorder(Biomarker_Short, Correlation_Abs), 
                                       y = Correlation, 
                                       fill = Direction)) +
  geom_col(alpha = 0.8) +
  geom_hline(yintercept = c(0.1, -0.1), linetype = "dashed", color = "red", alpha = 0.7) +
  facet_wrap(~ Group, scales = "free_y", ncol = 1) +
  coord_flip() +
  scale_fill_manual(values = c("Positive" = "#2E86AB", "Negative" = "#A23B72")) +
  labs(
    title = "Biomarker-Age Correlation Analysis (KDM)",
    subtitle = "Red dashed lines indicate KDM threshold (|r| = 0.1)",
    x = "Biomarkers (English Abbreviations)",
    y = "Pearson Correlation Coefficient",
    fill = "Correlation Direction"
  ) +
  theme_minimal() +
  theme(
    plot.title = element_text(hjust = 0.5, size = 16, face = "bold"),
    plot.subtitle = element_text(hjust = 0.5, size = 12, color = "gray60"),
    axis.text.x = element_text(angle = 0, hjust = 0.5),
    axis.text.y = element_text(size = 10),
    strip.text = element_text(size = 12, face = "bold"),
    legend.position = "bottom",
    panel.grid.minor = element_blank()
  )

# 保存PNG版本
ggsave("results/figures/feature-selection/kdm_biomarker_correlation_barplot.png", 
       p1, width = 12, height = 16, dpi = 300, bg = "white")
# 保存PDF版本
ggsave("results/figures/feature-selection/kdm_biomarker_correlation_barplot.pdf", 
       p1, width = 12, height = 16, bg = "white")

# 8.2 相关性热图矩阵 - 精美版本
# 使用英文缩写标志物名称以便显示
short_names <- apply_abbreviations(rownames(correlation_matrix))
rownames(correlation_matrix) <- colnames(correlation_matrix) <- short_names

# 创建显著性矩阵（用于标记）
sig_matrix <- cor_p_matrix < 0.05
sig_matrix[is.na(sig_matrix)] <- FALSE

# 生成PNG版本
png("results/figures/feature-selection/kdm_biomarker_correlation_heatmap.png", 
    width = 14, height = 12, units = "in", res = 300, bg = "white")
pheatmap(correlation_matrix,
         color = colorRampPalette(c("#67001F", "#B2182B", "#D6604D", "#F4A582",
                                  "#FDDBC7", "#FFFFFF", "#D1E5F0", "#92C5DE",
                                  "#4393C3", "#2166AC", "#053061"))(200),
         breaks = seq(-1, 1, length.out = 201),
         display_numbers = matrix(ifelse(sig_matrix, "*", ""), 
                                nrow = nrow(correlation_matrix)),
         number_color = "black",
         fontsize_number = 12,
         cluster_rows = TRUE,
         cluster_cols = TRUE,
         main = "Inter-Biomarker Correlation Matrix (KDM)\n(* indicates p < 0.05, English Abbreviations)",
         fontsize_row = 10,
         fontsize_col = 10,
         fontsize = 12,
         angle_col = 45,
         border_color = "gray90",
         cellwidth = 25,
         cellheight = 25)
dev.off()

# 生成PDF版本
pdf("results/figures/feature-selection/kdm_biomarker_correlation_heatmap.pdf", 
    width = 14, height = 12, bg = "white")
pheatmap(correlation_matrix,
         color = colorRampPalette(c("#67001F", "#B2182B", "#D6604D", "#F4A582",
                                  "#FDDBC7", "#FFFFFF", "#D1E5F0", "#92C5DE",
                                  "#4393C3", "#2166AC", "#053061"))(200),
         breaks = seq(-1, 1, length.out = 201),
         display_numbers = matrix(ifelse(sig_matrix, "*", ""), 
                                nrow = nrow(correlation_matrix)),
         number_color = "black",
         fontsize_number = 12,
         cluster_rows = TRUE,
         cluster_cols = TRUE,
         main = "Inter-Biomarker Correlation Matrix (KDM)\n(* indicates p < 0.05, English Abbreviations)",
         fontsize_row = 10,
         fontsize_col = 10,
         fontsize = 12,
         angle_col = 45,
         border_color = "gray90",
         cellwidth = 25,
         cellheight = 25)
dev.off()

# 8.3 共线性诊断图（VIF）
vif_plot_data <- vif_results %>%
  filter(!is.na(VIF)) %>%
  mutate(
    Biomarker_Short = apply_abbreviations(Biomarker),
    VIF_Level = case_when(
      VIF < 2 ~ "Low (< 2)",
      VIF < 5 ~ "Medium (2-5)",
      VIF < 10 ~ "High (5-10)",
      TRUE ~ "Very High (≥ 10)"
    )
  )

p3 <- ggplot(vif_plot_data, aes(x = reorder(Biomarker_Short, VIF), 
                               y = VIF, 
                               fill = VIF_Level)) +
  geom_col(alpha = 0.8) +
  geom_hline(yintercept = 2, linetype = "dashed", color = "red", size = 1) +
  facet_wrap(~ Group, scales = "free_y", ncol = 1) +
  coord_flip() +
  scale_fill_manual(values = c(
    "Low (< 2)" = "#2E8B57",
    "Medium (2-5)" = "#FFD700", 
    "High (5-10)" = "#FF8C00",
    "Very High (≥ 10)" = "#DC143C"
  )) +
  labs(
    title = "Biomarker Multicollinearity Diagnosis (VIF Analysis - KDM)",
    subtitle = "Red dashed line indicates VIF threshold = 2",
    x = "Biomarkers (English Abbreviations)",
    y = "Variance Inflation Factor (VIF)",
    fill = "VIF Level"
  ) +
  theme_minimal() +
  theme(
    plot.title = element_text(hjust = 0.5, size = 16, face = "bold"),
    plot.subtitle = element_text(hjust = 0.5, size = 12, color = "gray60"),
    axis.text.y = element_text(size = 9),
    strip.text = element_text(size = 12, face = "bold"),
    legend.position = "bottom",
    panel.grid.minor = element_blank()
  )

# 保存PNG版本
ggsave("results/figures/feature-selection/kdm_biomarker_vif_analysis.png", 
       p3, width = 12, height = 14, dpi = 300, bg = "white")
# 保存PDF版本
ggsave("results/figures/feature-selection/kdm_biomarker_vif_analysis.pdf", 
       p3, width = 12, height = 14, bg = "white")

# 8.4 综合筛选结果图
selection_summary <- comprehensive_results %>%
  group_by(Group) %>%
  summarise(
    Total = n(),
    Correlation_Pass = sum(Meet_Threshold, na.rm = TRUE),
    VIF_Pass = sum(Meet_VIF_Threshold, na.rm = TRUE),
    Final_Pass = sum(Final_Selection, na.rm = TRUE)
  ) %>%
  pivot_longer(cols = c(Total, Correlation_Pass, VIF_Pass, Final_Pass),
               names_to = "Criterion", 
               values_to = "Count") %>%
  mutate(
    Criterion = factor(Criterion, levels = c("Total", "Correlation_Pass", "VIF_Pass", "Final_Pass"),
                      labels = c("Total", "Correlation Filter", "VIF Filter", "Final Selection"))
  )

p4 <- ggplot(selection_summary, aes(x = Group, y = Count, fill = Criterion)) +
  geom_col(position = "dodge", alpha = 0.8) +
  geom_text(aes(label = Count), position = position_dodge(width = 0.9), 
            vjust = -0.5, size = 4, fontface = "bold") +
  scale_fill_brewer(palette = "Set2") +
  labs(
    title = "KDM Biomarker Selection Results Summary",
    subtitle = "Number of biomarkers passing each selection step",
    x = "Population Group",
    y = "Number of Biomarkers",
    fill = "Selection Criteria"
  ) +
  theme_minimal() +
  theme(
    plot.title = element_text(hjust = 0.5, size = 16, face = "bold"),
    plot.subtitle = element_text(hjust = 0.5, size = 12, color = "gray60"),
    axis.text.x = element_text(size = 12),
    legend.position = "bottom",
    panel.grid.minor = element_blank()
  )

# 保存PNG版本
ggsave("results/figures/feature-selection/kdm_biomarker_selection_summary.png", 
       p4, width = 10, height = 8, dpi = 300, bg = "white")
# 保存PDF版本
ggsave("results/figures/feature-selection/kdm_biomarker_selection_summary.pdf", 
       p4, width = 10, height = 8, bg = "white")

# =============================================================================
# 9. 生成分析报告
# =============================================================================

cat("正在生成分析报告...\n")

# 获取最终选择的生物标志物
final_selected <- comprehensive_results %>%
  filter(Final_Selection == TRUE) %>%
  group_by(Group) %>%
  summarise(Selected_Biomarkers = paste(Biomarker, collapse = "; "))

# 创建报告
report <- paste0(
  "# KDM生物标志物筛选分析报告\n\n",
  "## 分析概述\n",
  sprintf("- 数据样本数: %d\n", nrow(analysis_data)),
  sprintf("- 分析的生物标志物数量: %d\n", length(available_biomarkers)),
  sprintf("- 分析组别: 全人群、男性 (%d人)、女性 (%d人)\n\n", 
          nrow(male_data), nrow(female_data)),
  
  "## KDM筛选标准\n",
  "- 相关系数阈值: |r| > 0.1\n",
  "- 显著性水平: p < 0.05\n",
  "- 方差膨胀因子: VIF < 2\n\n",
  
  "## 筛选结果汇总\n"
)

for (group in c("All", "Male", "Female")) {
  group_data <- comprehensive_results[comprehensive_results$Group == group, ]
  total_n <- nrow(group_data)
  corr_pass <- sum(group_data$Meet_Threshold, na.rm = TRUE)
  vif_pass <- sum(group_data$Meet_VIF_Threshold, na.rm = TRUE)
  final_pass <- sum(group_data$Final_Selection, na.rm = TRUE)
  
  group_chinese <- case_when(
    group == "All" ~ "全人群",
    group == "Male" ~ "男性",
    group == "Female" ~ "女性"
  )
  
  report <- paste0(report, 
    sprintf("### %s\n", group_chinese),
    sprintf("- 总生物标志物数: %d\n", total_n),
    sprintf("- 通过相关性筛选: %d (%.1f%%)\n", corr_pass, corr_pass/total_n*100),
    sprintf("- 通过VIF筛选: %d (%.1f%%)\n", vif_pass, vif_pass/total_n*100),
    sprintf("- 最终筛选通过: %d (%.1f%%)\n", final_pass, final_pass/total_n*100),
    "\n"
  )
}

# 添加最终选择的生物标志物列表
report <- paste0(report, "## 最终选择的生物标志物\n\n")
for (i in 1:nrow(final_selected)) {
  group_chinese <- case_when(
    final_selected$Group[i] == "All" ~ "全人群",
    final_selected$Group[i] == "Male" ~ "男性", 
    final_selected$Group[i] == "Female" ~ "女性"
  )
  report <- paste0(report, 
    sprintf("### %s\n", group_chinese),
    sprintf("%s\n\n", final_selected$Selected_Biomarkers[i])
  )
}

# 保存报告
writeLines(report, "results/tables/feature-selection/kdm_analysis_report.md")

# =============================================================================
# 10. 完成提示
# =============================================================================

cat("\n" %+% paste0(rep("=", 70), collapse = "") %+% "\n")
cat("✅ KDM生物标志物筛选分析完成！\n\n")

cat("📊 生成的文件:\n")
cat("📋 表格文件:\n")
cat("  - results/tables/feature-selection/kdm_biomarker_correlation_analysis.xlsx\n")
cat("  - results/tables/feature-selection/kdm_biomarker_correlation_matrix.xlsx\n")
cat("  - results/tables/feature-selection/kdm_biomarker_selection_summary.xlsx\n")
cat("\n📈 图表文件:\n")
cat("  - results/figures/feature-selection/kdm_biomarker_correlation_barplot.png/.pdf\n")
cat("  - results/figures/feature-selection/kdm_biomarker_correlation_heatmap.png/.pdf\n")
cat("  - results/figures/feature-selection/kdm_biomarker_vif_analysis.png/.pdf\n")
cat("  - results/figures/feature-selection/kdm_biomarker_selection_summary.png/.pdf\n")
cat("\n📄 报告文件:\n")
cat("  - results/tables/feature-selection/kdm_analysis_report.md\n")

cat("\n" %+% paste0(rep("=", 70), collapse = "") %+% "\n")

# 显示基本统计信息
cat("📈 基本统计信息:\n")
print(summary_stats)
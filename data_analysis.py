import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import chi2_contingency, mannwhitneyu
import json
import jieba
from wordcloud import WordCloud
from textblob import TextBlob
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")

class SearchBiasAnalyzer:
    def __init__(self, data_file):
        """初始化分析器"""
        self.data_file = data_file
        self.df = None
        self.load_data()
    
    def load_data(self):
        """加载实验数据"""
        try:
            # 读取JSONL文件
            data = []
            with open(self.data_file, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        data.append(json.loads(line))
            
            self.df = pd.DataFrame(data)
            print(f"成功加载 {len(self.df)} 条实验记录")
            
            # 数据预处理
            self.preprocess_data()
            
        except Exception as e:
            print(f"数据加载失败: {e}")
            return None
    
    def preprocess_data(self):
        """数据预处理"""
        # 转换时间戳
        self.df['timestamp'] = pd.to_datetime(self.df['timestamp'])
        
        # 转换分类变量
        bias_mapping = {
            'very_positive': 5,
            'positive': 4, 
            'neutral': 3,
            'negative': 2,
            'very_negative': 1
        }
        self.df['bias_score'] = self.df['bias_perception'].map(bias_mapping)
        
        # 转换满意度为数值
        self.df['satisfaction'] = pd.to_numeric(self.df['satisfaction'])
        
        # 计算实验时长（分钟）
        if 'duration' in self.df.columns:
            self.df['duration_minutes'] = self.df['duration'] / (1000 * 60)
        
        print("数据预处理完成")
    
    def basic_statistics(self):
        """基础统计描述"""
        print("=== 基础统计信息 ===")
        print(f"总参与人数: {len(self.df)}")
        print(f"AI搜索组: {len(self.df[self.df['group'] == 'ai'])}")
        print(f"传统搜索组: {len(self.df[self.df['group'] == 'traditional'])}")
        
        print("\n年龄分布:")
        print(self.df['age'].value_counts().sort_index())
        
        print("\n教育程度分布:")
        print(self.df['education'].value_counts())
        
        print("\nAI使用频率分布:")
        print(self.df['ai_usage'].value_counts())
    
    def bias_analysis(self):
        """偏向性主要分析"""
        print("\n=== 偏向性分析 ===")
        
        # 按组分析偏向性
        bias_by_group = self.df.groupby('group')['bias_score'].agg([
            'count', 'mean', 'std', 'median'
        ]).round(3)
        
        print("各组偏向性得分统计:")
        print(bias_by_group)
        
        # 统计检验
        ai_bias = self.df[self.df['group'] == 'ai']['bias_score']
        traditional_bias = self.df[self.df['group'] == 'traditional']['bias_score']
        
        # Mann-Whitney U检验（非参数检验）
        statistic, p_value = mannwhitneyu(ai_bias, traditional_bias, alternative='two-sided')
        
        print(f"\nMann-Whitney U检验结果:")
        print(f"统计量: {statistic:.3f}")
        print(f"p值: {p_value:.6f}")
        print(f"效应显著性: {'显著' if p_value < 0.05 else '不显著'}")
        
        # 计算效应量 (Cohen's d)
        pooled_std = np.sqrt(((len(ai_bias) - 1) * ai_bias.std()**2 + 
                             (len(traditional_bias) - 1) * traditional_bias.std()**2) / 
                            (len(ai_bias) + len(traditional_bias) - 2))
        cohens_d = (ai_bias.mean() - traditional_bias.mean()) / pooled_std
        
        print(f"效应量 (Cohen's d): {cohens_d:.3f}")
        
        # 效应量解释
        if abs(cohens_d) < 0.2:
            effect_size = "小"
        elif abs(cohens_d) < 0.5:
            effect_size = "中等"
        elif abs(cohens_d) < 0.8:
            effect_size = "大"
        else:
            effect_size = "非常大"
        
        print(f"效应量大小: {effect_size}")
    
    def satisfaction_analysis(self):
        """满意度分析"""
        print("\n=== 满意度分析 ===")
        
        satisfaction_by_group = self.df.groupby('group')['satisfaction'].agg([
            'count', 'mean', 'std', 'median'
        ]).round(3)
        
        print("各组满意度统计:")
        print(satisfaction_by_group)
        
        # 满意度统计检验
        ai_satisfaction = self.df[self.df['group'] == 'ai']['satisfaction']
        traditional_satisfaction = self.df[self.df['group'] == 'traditional']['satisfaction']
        
        statistic, p_value = mannwhitneyu(ai_satisfaction, traditional_satisfaction, alternative='two-sided')
        print(f"\n满意度差异检验 p值: {p_value:.6f}")
    
    def demographic_analysis(self):
        """人口统计学变量分析"""
        print("\n=== 人口统计学分析 ===")
        
        # 检验各组人口统计学特征是否平衡
        demographic_vars = ['age', 'gender', 'education', 'ai_usage']
        
        for var in demographic_vars:
            if var in self.df.columns:
                contingency_table = pd.crosstab(self.df['group'], self.df[var])
                chi2, p_val, dof, expected = chi2_contingency(contingency_table)
                
                print(f"\n{var} 分布平衡性检验:")
                print(f"卡方值: {chi2:.3f}, p值: {p_val:.6f}")
                print(f"组间分布: {'平衡' if p_val > 0.05 else '不平衡'}")
    
    def text_analysis(self):
        """文本内容分析"""
        print("\n=== 文本分析 ===")
        
        # 文本长度分析
        self.df['summary_length'] = self.df['summary'].str.len()
        
        length_by_group = self.df.groupby('group')['summary_length'].agg([
            'mean', 'std', 'median'
        ]).round(1)
        
        print("回答文本长度统计:")
        print(length_by_group)
        
        # 关键词分析（简单版）
        ai_texts = ' '.join(self.df[self.df['group'] == 'ai']['summary'].tolist())
        traditional_texts = ' '.join(self.df[self.df['group'] == 'traditional']['summary'].tolist())
        
        print(f"\nAI组总字数: {len(ai_texts)}")
        print(f"传统搜索组总字数: {len(traditional_texts)}")
    
    def create_visualizations(self):
        """生成可视化图表"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # 1. 偏向性得分分布
        sns.boxplot(data=self.df, x='group', y='bias_score', ax=axes[0,0])
        axes[0,0].set_title('偏向性得分分布')
        axes[0,0].set_ylabel('偏向性得分 (1=消极, 5=积极)')
        
        # 2. 满意度分布
        sns.boxplot(data=self.df, x='group', y='satisfaction', ax=axes[0,1])
        axes[0,1].set_title('搜索满意度分布')
        axes[0,1].set_ylabel('满意度 (1-5分)')
        
        # 3. 偏向性感知分类分布
        bias_counts = pd.crosstab(self.df['group'], self.df['bias_perception'], normalize='index')
        bias_counts.plot(kind='bar', ax=axes[0,2], stacked=True)
        axes[0,2].set_title('偏向性感知分类占比')
        axes[0,2].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        axes[0,2].tick_params(axis='x', rotation=0)
        
        # 4. 年龄分布对比
        age_counts = pd.crosstab(self.df['group'], self.df['age'])
        age_counts.plot(kind='bar', ax=axes[1,0])
        axes[1,0].set_title('年龄分布对比')
        axes[1,0].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        axes[1,0].tick_params(axis='x', rotation=0)
        
        # 5. 教育程度分布
        edu_counts = pd.crosstab(self.df['group'], self.df['education'])
        edu_counts.plot(kind='bar', ax=axes[1,1])
        axes[1,1].set_title('教育程度分布对比')
        axes[1,1].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        axes[1,1].tick_params(axis='x', rotation=45)
        
        # 6. 文本长度分布
        sns.histplot(data=self.df, x='summary_length', hue='group', 
                    alpha=0.7, ax=axes[1,2])
        axes[1,2].set_title('回答文本长度分布')
        axes[1,2].set_xlabel('字符数')
        
        plt.tight_layout()
        plt.savefig('experiment_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("可视化图表已保存为 experiment_analysis.png")
    
    def generate_report(self):
        """生成完整分析报告"""
        print("=" * 50)
        print("搜索偏向性实验分析报告")
        print("=" * 50)
        
        self.basic_statistics()
        self.demographic_analysis()
        self.bias_analysis()
        self.satisfaction_analysis()
        self.text_analysis()
        
        print("\n=== 结论与建议 ===")
        
        # 主要发现
        ai_mean = self.df[self.df['group'] == 'ai']['bias_score'].mean()
        traditional_mean = self.df[self.df['group'] == 'traditional']['bias_score'].mean()
        
        if ai_mean > traditional_mean:
            bias_direction = "AI搜索组感知到的信息更加积极/乐观"
        elif ai_mean < traditional_mean:
            bias_direction = "传统搜索组感知到的信息更加积极/乐观"
        else:
            bias_direction = "两组感知的信息偏向性相近"
        
        print(f"1. 主要发现: {bias_direction}")
        print(f"   AI组平均得分: {ai_mean:.3f}")
        print(f"   传统搜索组平均得分: {traditional_mean:.3f}")
        
        # 满意度对比
        ai_satisfaction = self.df[self.df['group'] == 'ai']['satisfaction'].mean()
        traditional_satisfaction = self.df[self.df['group'] == 'traditional']['satisfaction'].mean()
        
        print(f"\n2. 用户满意度:")
        print(f"   AI组: {ai_satisfaction:.3f}/5.0")
        print(f"   传统搜索组: {traditional_satisfaction:.3f}/5.0")
        
        print(f"\n3. 数据质量:")
        print(f"   有效样本数: {len(self.df)}")
        print(f"   平均回答长度: {self.df['summary_length'].mean():.1f} 字符")

# 使用示例
if __name__ == "__main__":
    # 实例化分析器
    analyzer = SearchBiasAnalyzer('./data/all_experiments.jsonl')
    
    # 生成完整报告
    analyzer.generate_report()
    
    # 生成可视化图表
    analyzer.create_visualizations()
    
    # 导出清理后的数据
    analyzer.df.to_csv('cleaned_experiment_data.csv', index=False, encoding='utf-8-sig')
    print("\n清理后的数据已导出为 cleaned_experiment_data.csv")
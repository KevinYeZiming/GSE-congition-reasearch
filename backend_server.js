const express = require('express');
const fs = require('fs').promises;
const path = require('path');
const cors = require('cors');

const app = express();
const PORT = process.env.PORT || 3000;
const DATA_DIR = './data';

// 中间件
app.use(cors());
app.use(express.json({ limit: '10mb' }));
app.use(express.static('public'));

// 确保数据目录存在
async function ensureDataDir() {
    try {
        await fs.access(DATA_DIR);
    } catch {
        await fs.mkdir(DATA_DIR, { recursive: true });
    }
}

// 生成唯一ID
function generateId() {
    return Date.now().toString(36) + Math.random().toString(36).substr(2);
}

// 数据验证函数
function validateExperimentData(data) {
    const requiredFields = [
        'age', 'gender', 'education', 'ai_usage',
        'group', 'summary', 'bias_perception', 
        'satisfaction', 'source_type'
    ];
    
    for (const field of requiredFields) {
        if (!data[field]) {
            console.log(`缺失字段: ${field}`);
            return false;
        }
    }
    
    // 检查文本长度
    if (data.summary.length < 50 || data.summary.length > 1000) {
        console.log('总结文本长度不符合要求');
        return false;
    }
    
    return true;
}

// 保存实验数据
async function saveExperimentData(data) {
    const participantId = generateId();
    const timestamp = new Date().toISOString();
    
    const experimentRecord = {
        id: participantId,
        timestamp,
        ...data,
        ip: data.ip, // 记录IP用于去重（但不用于分析）
        user_agent: data.user_agent
    };
    
    // 保存单个文件
    const filename = `experiment_${participantId}_${Date.now()}.json`;
    await fs.writeFile(
        path.join(DATA_DIR, filename), 
        JSON.stringify(experimentRecord, null, 2)
    );
    
    // 追加到汇总文件
    const summaryFile = path.join(DATA_DIR, 'all_experiments.jsonl');
    const summaryLine = JSON.stringify(experimentRecord) + '\n';
    await fs.appendFile(summaryFile, summaryLine);
    
    return participantId;
}

// API路由

// 提交实验数据
app.post('/api/submit-experiment', async (req, res) => {
    try {
        const experimentData = {
            ...req.body,
            ip: req.ip,
            user_agent: req.get('User-Agent'),
            submit_time: new Date().toISOString()
        };
        
        // 验证数据
        if (!validateExperimentData(experimentData)) {
            return res.status(400).json({ 
                success: false, 
                error: '数据不完整或格式错误' 
            });
        }
        
        // 保存数据
        const participantId = await saveExperimentData(experimentData);
        
        res.json({ 
            success: true, 
            participant_id: participantId,
            participation_code: experimentData.participation_code
        });
        
    } catch (error) {
        console.error('保存数据失败:', error);
        res.status(500).json({ 
            success: false, 
            error: '服务器错误' 
        });
    }
});

// 获取实验统计（管理员用）
app.get('/api/stats', async (req, res) => {
    try {
        const files = await fs.readdir(DATA_DIR);
        const experimentFiles = files.filter(f => f.startsWith('experiment_'));
        
        let stats = {
            total_participants: experimentFiles.length,
            ai_group: 0,
            traditional_group: 0,
            age_distribution: {},
            education_distribution: {},
            completion_rate: 0
        };
        
        // 读取所有实验数据进行统计
        for (const file of experimentFiles) {
            try {
                const content = await fs.readFile(path.join(DATA_DIR, file), 'utf8');
                const data = JSON.parse(content);
                
                // 按组统计
                if (data.group === 'ai') stats.ai_group++;
                if (data.group === 'traditional') stats.traditional_group++;
                
                // 年龄分布
                stats.age_distribution[data.age] = 
                    (stats.age_distribution[data.age] || 0) + 1;
                
                // 教育分布
                stats.education_distribution[data.education] = 
                    (stats.education_distribution[data.education] || 0) + 1;
                    
            } catch (error) {
                console.error(`读取文件 ${file} 失败:`, error);
            }
        }
        
        res.json(stats);
        
    } catch (error) {
        console.error('获取统计失败:', error);
        res.status(500).json({ error: '服务器错误' });
    }
});

// 导出数据（管理员用）- CSV格式
app.get('/api/export-csv', async (req, res) => {
    try {
        const summaryFile = path.join(DATA_DIR, 'all_experiments.jsonl');
        const content = await fs.readFile(summaryFile, 'utf8');
        const lines = content.trim().split('\n');
        
        if (lines.length === 0) {
            return res.status(404).json({ error: '暂无数据' });
        }
        
        // 解析所有数据
        const experiments = lines.map(line => JSON.parse(line));
        
        // 生成CSV头部
        const headers = [
            'id', 'timestamp', 'group', 'age', 'gender', 'education', 
            'ai_usage', 'summary', 'bias_perception', 'satisfaction', 
            'source_type', 'duration', 'participation_code'
        ];
        
        // 生成CSV内容
        let csvContent = headers.join(',') + '\n';
        
        for (const exp of experiments) {
            const row = headers.map(header => {
                let value = exp[header] || '';
                // 处理包含逗号或换行的字段
                if (typeof value === 'string' && (value.includes(',') || value.includes('\n'))) {
                    value = '"' + value.replace(/"/g, '""') + '"';
                }
                return value;
            });
            csvContent += row.join(',') + '\n';
        }
        
        res.setHeader('Content-Type', 'text/csv; charset=utf-8');
        res.setHeader('Content-Disposition', 'attachment; filename=experiment_data.csv');
        res.send(csvContent);
        
    } catch (error) {
        console.error('导出CSV失败:', error);
        res.status(500).json({ error: '导出失败' });
    }
});

// 健康检查
app.get('/api/health', (req, res) => {
    res.json({ 
        status: 'ok', 
        timestamp: new Date().toISOString(),
        uptime: process.uptime()
    });
});

// 错误处理中间件
app.use((error, req, res, next) => {
    console.error('未处理的错误:', error);
    res.status(500).json({ error: '服务器内部错误' });
});

// 启动服务器
async function startServer() {
    await ensureDataDir();
    
    app.listen(PORT, () => {
        console.log(`服务器运行在 http://localhost:${PORT}`);
        console.log(`数据存储目录: ${path.resolve(DATA_DIR)}`);
    });
}

startServer().catch(console.error);

module.exports = app;
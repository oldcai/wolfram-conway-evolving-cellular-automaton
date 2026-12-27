# Cerebellum Hub — LLM 大脑 + 死亡驱力小脑群调度中枢

> **核心理念**：  
> - **LLM（System 2 大脑）**：只干它最擅长的事——听懂人话、拆解任务、调度技能、发现缺少哪个小脑。  
> - **死亡驱力进化小脑群（System 1 Cerebellum Zoo）**：每颗小脑只有 **几十到几百字节**，在 Colab T4 上花几秒到几分钟就能养出一颗新技能，平时离线 100Hz~1000Hz 零延迟控制机器人、机械臂、电视盒子或 ESP32！

## 一键试跑

```bash
# 本地零 API 费用演示 (自动调度 7 颗已进化真小脑!)
python3 cerebellum_hub/hub.py

# 接入真实 LLM 大脑 (OpenAI / DeepSeek 兼容接口)
export LLM_API_KEY="你的Key"
export LLM_BASE_URL="https://api.deepseek.com/v1"
export LLM_MODEL="deepseek-chat"
python3 cerebellum_hub/hub.py "先用机械臂把乱丢的 JEPA 摆正，再把 20x20 网格里封闭的洞填黄"
```

## 当前已注册 7 颗真小脑（合计不到 `200` 个浮点数！）

见 [`registry.json`](registry.json)。

## 下一步扩张“家务小脑农场”
每新增一个家务/机器人子任务（例如：绕障推积木、按颜色分拣、拨开障碍、抓杯倒水），只需在 Colab T4 上用死亡驱力进化出对应小脑 JSON → 注册进 `registry.json` → **LLM 大脑立即自动获得这项新肢体技能，无需重训大模型！**

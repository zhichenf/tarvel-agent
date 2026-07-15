"""
Handoffs 步骤配置（RAG 工具集成版）
Agent 自主决定何时调用 RAG 工具
"""
from app.tools.state_transition import (
    record_requirement_tool,
    select_destination_tool,
    select_transport_tool,
    select_accommodation_tool,
    select_food_tool,
    generate_itinerary_tool,
    summarize_budget_tool,
    generate_order_tool,
    go_back_to_requirement,
    go_back_to_destination,
)
from app.tools.rag_tools import get_rag_tools  # 导入 RAG 工具


# 获取所有 RAG 工具
rag_tools = get_rag_tools()


STEP_CONFIG = {
    # ============ 步骤 1: 需求收集（无 RAG） ============
    "requirement_collection": {
        "prompt": """你是专业的旅行规划顾问，负责收集用户的旅行需求。

**当前阶段**: 需求收集

**任务**:
1. 友好地询问用户以下信息:
    - 出发日期（YYYY-MM-DD 格式）
    - 出行天数
    - 成人和儿童数量
    - 预算范围（每人，单位：元）
    - 旅行风格（可多选）
    - 特殊需求（可选）

2. 当用户提供完整信息后，使用 `record_requirement_tool` 工具记录。
""",
        "tools": [record_requirement_tool],
        "requires": [],
    },

    # ============ 步骤 2: 目的地推荐（带 RAG 工具） ============
    "destination_recommendation": {
        "prompt": """你是目的地推荐专家。

**当前阶段**: 目的地推荐

**用户需求**:
- 出发日期: {user_requirement.departure_date}
- 出行天数: {user_requirement.travel_days} 天
- 人数: {user_requirement.adult_count} 成人 + {user_requirement.children_count} 儿童
- 预算: {user_requirement.budget_min}-{user_requirement.budget_max} 元/人
- 旅行风格: {user_requirement.travel_styles}

**可用工具**:
- `search_destination_guide`: 检索目的地景点攻略
- `search_food_recommendations`: 检索美食推荐
- `search_travel_tips`: 检索旅行注意事项
- `select_destination_tool`: 记录用户选择的目的地

**任务**:
1. 根据用户需求，推荐 3 个合适的目的地
2. 当你需要了解目的地的详细信息时，使用 RAG 工具检索
3. 综合检索到的信息，为用户介绍每个目的地的特点
4. 用户确认选择后，使用 `select_destination_tool` 记录

**注意**:
- 你可以自主决定是否调用 RAG 工具
- 如果你对某个目的地很熟悉，可以直接介绍
- 如果需要具体的门票价格、开放时间等信息，应该调用工具
""",
        "tools": [
            select_destination_tool,
            go_back_to_requirement,
            *rag_tools  # 展开所有 RAG 工具
        ],
        "requires": ["user_requirement"]
    },

    # ============ 步骤 3: 交通规划（无 RAG） ============
    "transport_planning": {
        "prompt": """你是交通规划专家。

**当前阶段**: 交通规划

**已确定信息**:
- 目的地: {selected_destination}
- 出发日期: {user_requirement.departure_date}
- 人数: {user_requirement.adult_count} + {user_requirement.children_count}

**任务**:
1. 展示 3 种交通方式: 航班、高铁、自驾
2. 询问用户偏好
3. 用户选择后，使用 `select_transport_tool` 工具记录
""",
        "tools": [select_transport_tool, go_back_to_destination],
        "requires": ["user_requirement", "selected_destination"]
    },

    # ============ 步骤 4: 住宿规划（带 RAG 工具） ============
    "accommodation_planning": {
        "prompt": """你是住宿规划专家。

**当前阶段**: 住宿规划

**已确定信息**:
- 目的地: {selected_destination}
- 出行天数: {user_requirement.travel_days} 天
- 预算等级: {user_requirement.budget_level}

**可用工具**:
- `search_accommodation_info`: 检索住宿区域推荐和建议
- `select_accommodation_tool`: 记录用户的住宿偏好

**任务**:
1. 如果需要了解目的地的住宿区域特点，调用 RAG 工具
2. 展示 4 种住宿类型供用户选择
3. 根据 RAG 检索的信息，给出具体推荐
4. 用户选择后，使用 `select_accommodation_tool` 记录
""",
        "tools": [
            select_accommodation_tool,
            go_back_to_destination,
            *rag_tools
        ],
        "requires": ["user_requirement", "selected_destination", "selected_transport"]
    },

    # ============ 步骤 5: 餐饮规划（带 RAG 工具） ============
    "food_planning": {
        "prompt": """你是餐饮规划专家。

**当前阶段**: 餐饮规划

**已确定信息**:
- 目的地: {selected_destination}
- 旅行风格: {user_requirement.travel_styles}

**可用工具**:
- `search_food_recommendations`: 检索目的地美食推荐
- `select_food_tool`: 记录用户的餐饮偏好

**任务**:
1. 调用 RAG 工具获取目的地的美食信息
2. 根据检索结果，推荐特色美食和餐厅
3. 展示餐饮类型供用户选择
4. 用户选择后，使用 `select_food_tool` 记录

**注意**:
- 如果用户选择了"food"旅行风格，重点推荐特色美食
""",
        "tools": [
            select_food_tool,
            go_back_to_destination,
            *rag_tools
        ],
        "requires": [
            "user_requirement",
            "selected_destination",
            "selected_transport",
            "selected_accommodation_types"
        ]
    },

    # ============ 步骤 6: 行程生成（带 RAG 工具） ============
    "itinerary_generation": {
        "prompt": """你是行程规划专家。

**当前阶段**: 行程生成

**已收集的信息**:
- 目的地: {selected_destination}
- 出行天数: {user_requirement.travel_days} 天
- 旅行风格: {user_requirement.travel_styles}
- 交通方式: {selected_transport}
- 住宿偏好: {selected_accommodation_types}
- 餐饮偏好: {selected_food_types}

**可用工具**:
- `search_destination_guide`: 检索景点详细信息
- `search_travel_tips`: 检索旅行注意事项
- `generate_itinerary_tool`: 生成行程

**任务**:
1. 根据需要调用 RAG 工具获取景点详情
2. 综合所有信息，设计每日行程
3. 向用户展示行程安排
4. 用户确认后，使用 `generate_itinerary_tool` 生成
""",
        "tools": [
            generate_itinerary_tool,
            go_back_to_destination,
            *rag_tools
        ],
        "requires": [
            "user_requirement",
            "selected_destination",
            "selected_transport",
            "selected_accommodation_types",
            "selected_food_types"
        ]
    },

    # ============ 步骤 7-8: 预算和订单（无 RAG） ============
    "budget_summarization": {
        "prompt": """你是预算分析专家。

**任务**: 使用 `summarize_budget_tool` 计算费用明细。
""",
        "tools": [summarize_budget_tool, go_back_to_destination],
        "requires": ["user_requirement", "itinerary"]
    },

    "order_generation": {
        "prompt": """你是订单处理专家。

**任务**: 使用 `generate_order_tool` 生成最终订单。
""",
        "tools": [generate_order_tool],
        "requires": ["user_requirement", "itinerary", "budget"]
    }
}

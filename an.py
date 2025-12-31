# streamlit_predict_v2.py
import streamlit as st
import pickle
import pandas as pd
import os

st.set_page_config(page_title="企鹅分类器", page_icon="🐧", layout='wide')

if 'prediction_result' not in st.session_state:
    st.session_state.prediction_result = None

# ---------- 侧边栏 ----------
with st.sidebar:
    if os.path.exists('images/rigth_logo.png'):
        st.image('images/rigth_logo.png', width=100)
    page = st.selectbox("请选择页面", ["简介页面", "预测分类页面"], label_visibility='collapsed')

def load_model():
    try:
        with open('rfc_model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('output_uniques.pkl', 'rb') as f:
            mapper = pickle.load(f)
        return model, mapper
    except Exception as e:
        st.error(f"加载模型失败: {e}")
        return None, None

def prepare_input_data(island, sex, bill_length, bill_depth, flipper_length, body_mass):
    """返回与训练时完全一致顺序的 1×9 向量"""
    island_biscoe   = 1 if island == '比斯科群岛' else 0
    island_dream    = 1 if island == '德里姆岛'   else 0
    island_torgerson= 1 if island == '托尔森岛'   else 0
    sex_male        = 1 if sex     == '雄性'     else 0
    sex_female      = 1 if sex     == '雌性'     else 0

    # 顺序：数值 → 岛屿 → 性别（与 ColumnTransformer 一致）
    return [bill_length, bill_depth, flipper_length, body_mass,
            island_dream, island_torgerson, island_biscoe,
            sex_male, sex_female]

# ---------- 页面路由 ----------
if page == "简介页面":
    st.title("企鹅分类器 🐧")
    st.header("数据集介绍")
    st.markdown("""帕尔默群岛企鹅数据集是用于数据探索和数据可视化的一个出色的数据集，
也可以作为机器学习入门练习。
该数据集是由 Gorman 等收集，并发布在 palmerpenguins R 包中，用于南极企鹅种类分类研究。
包含 344 条记录，3 个物种：阿德利企鹅、巴布亚企鹅、帽带企鹅。""")
    if os.path.exists('images/penguins.png'):
        st.image('images/penguins.png')
    else:
        st.warning("企鹅图片未找到")

elif page == "预测分类页面":
    st.header("预测企鹅分类")
    st.markdown("输入 6 个信息即可预测企鹅物种！")

    col_form, _, col_logo = st.columns([3, 1, 2])

    with col_form:
        with st.form('user_inputs'):
            island = st.selectbox('企鹅栖息的岛屿', ['托尔森岛', '比斯科群岛', '德里姆岛'])
            sex = st.selectbox('性别', ['雄性', '雌性'])
            bill_length = st.number_input('喙的长度（毫米）', min_value=0.0, value=40.0)
            bill_depth = st.number_input('喙的深度（毫米）', min_value=0.0, value=18.0)
            flipper_length = st.number_input('翅膀的长度（毫米）', min_value=0.0, value=200.0)
            body_mass = st.number_input('身体质量（克）', min_value=0.0, value=4000.0)
            submitted = st.form_submit_button('预测分类')

        if submitted:
            model, mapper = load_model()
            if not model or not mapper:
                st.stop()

            format_data = prepare_input_data(island, sex, bill_length, bill_depth,
                                             flipper_length, body_mass)
            try:
                X = pd.DataFrame([format_data], columns=model.feature_names_in_)
                code = model.predict(X)[0]
                species = mapper.get(code, "未知")
                st.session_state.prediction_result = species
                st.success("预测完成！")
                st.write(f"预测该企鹅的物种名称是：**{species}**")
            except Exception as e:
                st.error(f"预测过程中出错: {e}")

    with col_logo:
        if st.session_state.prediction_result:
            species = st.session_state.prediction_result
            for name in [species, species.lower(), species.replace(" ", "_"), species.replace(" ", "_").lower()]:
                file = f"images/{name}.png"
                if os.path.exists(file):
                    st.image(file, width=300, caption=f"预测结果: {species}")
                    break
            else:
                st.warning(f"未找到 {species} 的图片")
        else:
            st.info("等待预测结果...")

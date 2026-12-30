import streamlit as st
import pubchempy as pcp
import pandas as pd
import numpy as np
from molecule_3d import generate_3d_image
from rdkit import Chem
from rdkit.Chem import Draw, Descriptors, Lipinski
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(
    page_title="PharmaAI Dashboard",
    page_icon="💊",
    layout="wide"
)
st.markdown("""
<style>
.stApp {
    background-color: #0B1120;
    color: #E2E8F0;
}

[data-testid="stSidebar"] {
    background-color: #111827;
}

[data-testid="stMetric"] {
    background-color: #1E293B;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #334155;
}

.stButton > button {
    background-color: #2563EB;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 10px 20px;
}

.stButton > button:hover {
    background-color: #1D4ED8;
    color: white;
}

h1, h2, h3 {
    color: #60A5FA;
}
[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #06152f,
        #0b2852,
        #06152f
    );
    border-right: 1px solid #168bff;
}

[data-testid="stSidebar"] label {
    color: #dbeafe !important;
    font-weight: 600;
}

[data-testid="stSidebar"] [role="radiogroup"] {
    gap: 10px;
}
[data-testid="stSidebar"] [role="radiogroup"] label {
    background: #102b50;
    padding: 10px;
    border-radius: 9px;
    margin-bottom: 5px;
    border: 1px solid #183e70;
}

[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background: #0756b8;
    border-color: #35c7ff;
}
</style>
""", unsafe_allow_html=True)
# Demo ML model: synthetic training data only
X_train = np.array([
    [150, 1.0, 30, 1, 2],
    [250, 2.0, 50, 2, 4],
    [350, 3.0, 70, 3, 5],
    [450, 4.0, 90, 4, 7],
    [180, 0.5, 20, 1, 1],
    [300, 2.5, 60, 2, 3],
    [220, 1.5, 40, 1, 3],
    [400, 3.5, 80, 3, 6]
])
y_train = np.array([1, 1, 0, 0, 1, 0, 1, 0])

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)


def get_drug_data(name):
    search_name = name.strip()

    if not search_name:
        return None

    # Common brand name to generic name mapping
    brand_names = {
        "dolo 650": "Paracetamol",
        "dolo": "Paracetamol",
        "crocin": "Paracetamol",
        "calpol": "Paracetamol"
    }

    lookup_name = brand_names.get(search_name.lower(), search_name)

    compounds = []

    # Search using the original or mapped name
    for query in [lookup_name, search_name]:
        try:
            compounds = pcp.get_compounds(query, "name")
        except Exception:
            compounds = []

        if compounds:
            break

    # Try synonym search if needed
    if not compounds:
        try:
            compounds = pcp.get_compounds(lookup_name, "synonym")
        except Exception:
            compounds = []

    if not compounds:
        return None

    for drug in compounds:
        try:
            smiles = drug.connectivity_smiles or drug.canonical_smiles
            molecule = Chem.MolFromSmiles(smiles)

            if molecule is None:
                continue

            return {
                "Name": drug.iupac_name or lookup_name,
                "Search Name": search_name,
                "Generic Name": lookup_name,
                "Formula": drug.molecular_formula,
                "Molecular Weight": round(Descriptors.MolWt(molecule), 2),
                "LogP": round(Descriptors.MolLogP(molecule), 2),
                "TPSA": round(Descriptors.TPSA(molecule), 2),
                "H-Bond Donors": Lipinski.NumHDonors(molecule),
                "H-Bond Acceptors": Lipinski.NumHAcceptors(molecule),
                "Molecule": molecule
            }

        except Exception:
            continue

    return None

# Sidebar
st.sidebar.title("💊 PharmaAI")
page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
"Drug Analysis",
"Compound Comparison",
"About Project",
"3D Molecular Viewer",
"AI Drug Predictor",
"Drug Interaction Checker",
"Toxicity Prediction",
"ADMET Analysis",
"Molecular Analytics",
"PDF Report Generator",
"Drug Database",
"Molecular Similarity Search",
"Virtual Screening",
"SMILES to 3D Molecular Structure",
"Functional Group Detector",
"Lipinski Rule Checker",
"AI Research Assistant",
"Advanced Drug Search",
"Molecular Docking Visualization",
"Generic vs Brand Comparison",
"Active Ingredient Analyzer",
"Drug Classification",
"FDA Label Viewer",
"Medicine Safety Report",
"Chemical Formula Analyzer",
"Research Data Explorer",
"Medicine Uses & Side Effects",
    ]
)
page = st.session_state.get("selected_page", page)


# Header
st.title("💊 PharmaAI")
st.subheader("AI-Based Drug Discovery and Virtual Screening System")
st.caption("Molecular information and educational computational screening")

features = [
    ("Dashboard", "🏠", "Pharmaceutical Intelligence Dashboard"),
    ("Drug Analysis", "💊", "Analyze drug molecular properties"),
    ("Compound Comparison", "⚖️", "Compare chemical compounds"),
    ("About Project", "📚", "Learn about PharmaAI"),
    ("3D Molecular Viewer", "🧊", "View 3D molecular structures"),
    ("AI Drug Predictor", "🤖", "AI-based drug analysis demonstration"),
    ("Drug Interaction Checker", "🔬", "Explore drug interactions"),
    ("Toxicity Prediction", "⚠️", "Educational toxicity analysis"),
    ("ADMET Analysis", "🧪", "Analyze ADMET properties"),
    ("Molecular Analytics", "📊", "Molecular data analytics"),
    ("PDF Report Generator", "📄", "Generate research reports"),
    ("Drug Database", "🗂️", "Explore drug information"),
    ("Molecular Similarity Search", "🔍", "Find similar molecules"),
    ("Virtual Screening", "🧬", "Virtual compound screening"),
    ("SMILES to 3D Molecular Structure", "🧫", "Generate 3D structures"),
    ("Functional Group Detector", "⚗️", "Identify functional groups"),
    ("Lipinski Rule Checker", "📋", "Check Lipinski rules"),
    ("AI Research Assistant", "🧠", "Pharmaceutical research assistant"),
    ("Advanced Drug Search", "🔎", "Advanced drug information search"),
    ("Molecular Structure Generator", "🧩", "Generate molecular structures"),
    ("Chemical Formula Analyzer", "🧮", "Analyze chemical formulas"),
    ("Research Data Explorer", "📈", "Explore research data"),
    ("Medicine Uses & Side Effects", "💊",
 "Medicine uses, side effects and precautions"),
 ("Generic vs Brand Comparison", "⚖️",
 "Compare generic and brand medicines"),
("Active Ingredient Analyzer", "🧪",
 "Analyze active medicine ingredients"),
("Drug Classification", "💊",
 "Explore medicine classifications"),
("FDA Label Viewer", "📄",
 "View official FDA drug labels"),
("Medicine Safety Report", "📋",
 "Generate medicine safety reports")

] 
if page == "Dashboard":

    st.title("💊 PharmaAI Dashboard")
    st.caption("AI-Based Pharmaceutical Intelligence Platform")

    # Welcome Box
    st.markdown("""
    <div style="
        background:linear-gradient(120deg,#172554,#1e3a8a);
        padding:28px;
        border-radius:15px;
        margin:15px 0;
        border:1px solid #3b82f6;
    ">
        <h2 style="color:white;">Welcome to PharmaAI 🚀</h2>
        <p style="color:#dbeafe;font-size:17px;">
            AI-Powered Pharmaceutical Research & Molecular Intelligence
        </p>
        <p style="color:#bfdbfe;">
            Explore drug analysis, molecular structures, AI demonstrations
            and pharmaceutical research tools.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # Statistics Boxes
    col1, col2, col3, col4 = st.columns(4)

    stats = [
        ("22", "Project Modules", "🧬"),
        ("RDKit", "Molecular Toolkit", "🔬"),
        ("Random Forest", "ML Algorithm", "🤖"),
        ("Ready", "3D Renderer", "🧊")
    ]

    for col, stat in zip([col1, col2, col3, col4], stats):
        with col:
            st.markdown(f"""
            <div style="
                background:linear-gradient(120deg,#172554,#1e3a8a);
                padding:18px 10px;
                border-radius:12px;
                text-align:center;
                min-height:125px;
                border:1px solid #3b82f6;
            ">
                <h2 style="color:white;">{stat[0]}</h2>
                <p style="color:#dbeafe;">{stat[2]} {stat[1]}</p>
            </div>
            """, unsafe_allow_html=True)

    st.divider()

    # Feature Boxes
    st.subheader("🧬 Explore PharmaAI Features")

    for i in range(0, len(features), 3):

        cols = st.columns(3)

        for j, feature in enumerate(features[i:i+3]):

            name = feature[0]
            icon = feature[1] if len(feature) > 1 else "🧪"
            description = feature[2] if len(feature) > 2 else ""

            with cols[j]:

                st.markdown(f"""
                <div style="
                    background:linear-gradient(120deg,#172554,#1e3a8a);
                    padding:18px;
                    border-radius:12px;
                    min-height:150px;
                    margin-bottom:8px;
                    border:1px solid #3b82f6;
                ">
                    <h2 style="text-align:center;">{icon}</h2>
                    <h4 style="color:white;">{name}</h4>
                    <p style="color:#dbeafe;">{description}</p>
                </div>
                """, unsafe_allow_html=True)

                if st.button(
                    f"Open {name}",
                    key=f"dashboard_{i+j}_{name}",
                    use_container_width=True
                ):
                    st.session_state.selected_page = name
                    st.rerun()

    st.divider()

    # About and Activity Boxes
    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("""
        <div style="
            background:linear-gradient(120deg,#172554,#1e3a8a);
            padding:20px;
            border-radius:12px;
            border:1px solid #3b82f6;
            min-height:170px;
        ">
            <h3 style="color:white;">📚 About PharmaAI</h3>
            <p style="color:#dbeafe;">
                PharmaAI is an educational pharmaceutical research platform
                developed using Python, Streamlit and RDKit.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col_right:
        st.markdown("""
        <div style="
            background:linear-gradient(120deg,#172554,#1e3a8a);
            padding:20px;
            border-radius:12px;
            border:1px solid #3b82f6;
            min-height:170px;
        ">
            <h3 style="color:white;">🕒 Recent Activity</h3>
            <p style="color:#dbeafe;">💊 Drug Analysis</p>
            <p style="color:#dbeafe;">🔬 Virtual Screening</p>
            <p style="color:#dbeafe;">📊 Molecular Analytics</p>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    st.warning(
        "PharmaAI is an educational research platform. "
        "Its demonstration features are not clinically validated."
    )
elif page == "Drug Analysis":
    st.header("Drug Analysis")
drug_name = st.text_input("Enter Drug Name")
if st.button("Analyze Drug"):
 if drug_name.strip():
            try:
                data = get_drug_data(drug_name)

                if data:
                    st.success("Drug Found!")

                    st.write("Molecular Formula:", data["Formula"])
                    st.write("Molecular Weight:", data["Molecular Weight"])

                    st.subheader("Molecular Structure")
                    st.image(Draw.MolToImage(data["Molecule"]))

                    st.subheader("Molecular Properties")
                    st.write("LogP:", data["LogP"])
                    st.write("TPSA:", data["TPSA"])
                    st.write("H-Bond Donors:", data["H-Bond Donors"])
                    st.write("H-Bond Acceptors:", data["H-Bond Acceptors"])

                    features = np.array([[
                        data["Molecular Weight"],
                        data["LogP"],
                        data["TPSA"],
                        data["H-Bond Donors"],
                        data["H-Bond Acceptors"]
                    ]])

                    prediction = model.predict(features)[0]
                    score = model.predict_proba(features)[0][1] * 100

                    st.subheader("Virtual Screening Demo")
                    st.write("Demo Class:", "Group A" if prediction == 1 else "Group B")
                    st.write("Demo Score:", round(score, 2), "%")
                    st.caption("Synthetic demonstration only; not biological evidence.")

                else:
                    st.warning("Drug not found.")

            except Exception as e:
                st.error(f"Error: {e}")
                
            else:
                     st.warning("Please enter a drug name.")

elif page == "Compound Comparison":
 st.header("Compound Comparison")
 col1 , col2 = st.columns(2)
 with col1:
        drug1 = st.text_input("First Drug", "Aspirin", key="first_drug_input")

 with col2:
     drug2 = st.text_input("Second Drug", "Paracetamol", key="second_drug_input")

if st.button("Compare Compounds"):
        try:
            data1 = get_drug_data(drug1)
            data2 = get_drug_data(drug2)

            if data1 and data2:
                comparison = pd.DataFrame([
                    {k: v for k, v in data1.items() if k != "Molecule"},
                    {k: v for k, v in data2.items() if k != "Molecule"}
                ])

                st.success("Comparison Completed!")
                st.dataframe(comparison, use_container_width=True)

                col1, col2 = st.columns(2)

                with col1:
                    st.write(data1["Name"])
                    st.image(Draw.MolToImage(data1["Molecule"]))

                with col2:
                    st.write(data2["Name"])
                    st.image(Draw.MolToImage(data2["Molecule"]))

            else:
                st.warning("One or both drugs were not found.")

        except Exception as e:
            st.error(f"Error: {e}")

elif page == "3D Molecular Viewer":

    st.header("🧬 3D Molecular Viewer")
    st.write("Generate high-resolution 3D molecular structures.")

    drug_name = st.text_input("Enter Drug Name", "Aspirin", key="viewer_drug_input")

    if st.button("Generate 3D Structure"):

        try:
            compound = pcp.get_compounds(drug_name, "name")

            if compound and compound[0].isomeric_smiles:
                smiles = compound[0].isomeric_smiles
                image_data = generate_3d_image(smiles)

                st.image(image_data, caption=f"{drug_name} 3D Structure")

                st.download_button(
                    "Download 8K PNG",
                    data=image_data,
                    file_name=f"{drug_name}_3D_8K.png",
                    mime="image/png"
                )
            else:
                st.error("Drug not found on PubChem.")

        except Exception as e:
            st.error(f"Error: {e}")


elif page == "SMILES to 3D Molecular Structure":

    st.header("🧬 SMILES to 3D Molecular Structure")
    st.write("Generate 3D molecular structures using SMILES code.")

    smiles = st.text_area(
        "Enter SMILES Code",
        placeholder="Paste your SMILES code here"
    )

    if st.button("Generate 3D Molecule"):

        try:
            if not smiles.strip():
                st.warning("Please enter a SMILES code.")
            else:
                molecule = Chem.MolFromSmiles(smiles.strip())

                if molecule is None:
                    st.error("Invalid SMILES Code.")
                else:
                    image_data = generate_3d_image(smiles.strip())

                    st.success("3D Structure Generated!")
                    st.image(image_data, caption="3D Molecular Structure")

                    st.download_button(
                        "Download 3D PNG",
                        data=image_data,
                        file_name="SMILES_3D_Molecule.png",
                        mime="image/png"
                    )

        except Exception as e:
            st.error(f"Error: {e}")

elif page == "AI Drug Predictor":

    st.header("🤖 AI Drug Predictor")
    st.write("Educational molecular property analysis")

    drug_name = st.text_input(
        "Enter Drug Name",
        "Aspirin",
        key="ai_predictor_input"
    )

    if st.button("Predict Drug Properties", key="predict_properties"):

        try:
            data = get_drug_data(drug_name)

            if data:
                st.success("Molecular Analysis Completed!")

                col1, col2, col3 = st.columns(3)

                col1.metric("Molecular Weight", data["Molecular Weight"])
                col2.metric("LogP", data["LogP"])
                col3.metric("TPSA", data["TPSA"])

                st.subheader("Molecular Information")
                st.write("Formula:", data["Formula"])
                st.write("H-Bond Donors:", data["H-Bond Donors"])
                st.write("H-Bond Acceptors:", data["H-Bond Acceptors"])

                st.subheader("AI Screening Demo")
                st.info(
                    "This page displays molecular properties. "
                    "A scientifically validated prediction model "
                    "has not yet been integrated."
                )

            else:
                st.warning("Drug not found.")

        except Exception as e:
            st.error(f"Error: {e}")

elif page == "Drug Interaction Checker":

    st.header("💊 Drug Interaction Checker")
    st.write(
        "Educational tool for reviewing two pharmaceutical compounds."
    )

    col1, col2 = st.columns(2)

    with col1:
        drug1 = st.text_input(
            "First Drug",
            "Aspirin",
            key="interaction_drug1"
        )

    with col2:
        drug2 = st.text_input(
            "Second Drug",
            "Ibuprofen",
            key="interaction_drug2"
        )

    if st.button("Check Interaction", key="check_interaction"):

        if not drug1.strip() or not drug2.strip():
            st.warning("Please enter both drug names.")

        elif drug1.strip().lower() == drug2.strip().lower():
            st.warning("Please enter two different drug names.")

        else:
            st.subheader("Drug Information")

            for drug_name in [drug1.strip(), drug2.strip()]:

                st.write(f"### {drug_name}")

                try:
                    data = get_drug_data(drug_name)

                    if data:
                        st.success("Compound information found.")

                        st.write("**Chemical Name:**", data["Name"])
                        st.write("**Formula:**", data["Formula"])
                        st.write(
                            "**Molecular Weight:**",
                            data["Molecular Weight"]
                        )
                    else:
                        st.warning(
                            f"No compound record found for {drug_name}."
                        )

                except Exception:
                    st.warning(
                        f"Could not retrieve information for {drug_name}."
                    )

            st.divider()

            st.warning(
                "Important: This module does not detect or verify "
                "drug interactions. A verified interaction database "
                "is not connected. Do not use this tool to make "
                "medication safety decisions."
            )

    st.caption(
        "Educational research prototype — not for clinical use."
    )
elif page == "Toxicity Prediction":

    st.header("🧪 Toxicity Analysis")

    st.write(
        "Educational molecular property analysis "
        "for pharmaceutical research."
    )

    drug_name = st.text_input(
        "Enter Compound Name",
        "Aspirin",
        key="toxicity_input"
    )

    if st.button("Analyze Compound", key="toxicity_analysis_button"):

        if not drug_name.strip():
            st.warning("Please enter a compound name.")

        else:
            try:
                data = get_drug_data(drug_name.strip())

                if data:
                    st.success("Molecular Data Retrieved Successfully!")

                    st.subheader("Molecular Properties")

                    col1, col2, col3 = st.columns(3)

                    col1.metric(
                        "Molecular Weight",
                        data["Molecular Weight"]
                    )

                    col2.metric("LogP", data["LogP"])
                    col3.metric("TPSA", data["TPSA"])

                    st.subheader("Chemical Information")

                    st.write("**Compound:**", data["Name"])
                    st.write("**Formula:**", data["Formula"])
                    st.write("**H-Bond Donors:**", data["H-Bond Donors"])
                    st.write("**H-Bond Acceptors:**", data["H-Bond Acceptors"])

                    st.subheader("Toxicity Assessment Status")

                    st.warning(
                        "A validated toxicity prediction model "
                        "is not integrated into this application."
                    )

                    st.info(
                        "Molecular properties alone cannot establish "
                        "whether a compound is toxic or safe. "
                        "No toxicity classification is provided."
                    )

                else:
                    st.warning("Compound not found in PubChem.")

            except Exception as e:
                st.error(f"Analysis Error: {e}")

    st.caption(
        "Educational research prototype — not for clinical use."
    )
elif page == "Functional Group Detector":

    st.header("🧪 Functional Group Detector")

    st.write("Identify functional groups from a molecular SMILES code.")

    smiles = st.text_area(
        "Enter SMILES Code",
        placeholder="Paste your SMILES code here",
        key="functional_group_smiles"
    )

    if st.button("Detect Functional Groups"):

        if not smiles.strip():
            st.warning("Please enter a SMILES code.")

        else:
            try:
                molecule = Chem.MolFromSmiles(smiles.strip())

                if molecule is None:
                    st.error("Invalid SMILES Code.")

                else:
                    functional_groups = {
                        "Alcohol": "[CX4][OX2H]",
                        "Phenol": "[OX2H]c",
                        "Carboxylic Acid": "C(=O)[OX2H1]",
                        "Ester": "C(=O)O[#6]",
                        "Amide": "C(=O)N",
                        "Amine": "[NX3;H2,H1;!$(NC=O)]",
                        "Aldehyde": "[CX3H1](=O)[#6]",
                        "Ketone": "[#6][CX3](=O)[#6]",
                        "Ether": "[OD2]([#6])[#6]",
                        "Alkene": "C=C",
                        "Alkyne": "C#C",
                        "Nitrile": "C#N",
                        "Aromatic Ring": "c1ccccc1",
                        "Halide": "[F,Cl,Br,I]"
                    }

                    found_groups = []

                    for group, pattern in functional_groups.items():

                        query = Chem.MolFromSmarts(pattern)

                        if molecule.HasSubstructMatch(query):
                            found_groups.append(group)

                    st.subheader("Detection Results")

                    if found_groups:
                        st.success("Functional Groups Detected!")

                        for group in found_groups:
                            st.write("✅", group)

                    else:
                        st.info("No listed functional groups detected.")

            except Exception as e:
                st.error(f"Error: {e}")     
elif page == "Lipinski Rule Checker":

    st.header("💊 Lipinski Rule of Five Checker")

    st.write("Educational drug-likeness property analysis.")

    drug_name = st.text_input(
        "Enter Drug Name",
        "Aspirin",
        key="lipinski_drug"
    )

    if st.button("Check Lipinski Rules"):

        try:
            data = get_drug_data(drug_name)

            if data:

                mw = float(data["Molecular Weight"])
                logp = float(data["LogP"])
                hbd = int(data["H-Bond Donors"])
                hba = int(data["H-Bond Acceptors"])

                st.subheader("Molecular Properties")

                col1, col2 = st.columns(2)
                col1.metric("Molecular Weight", round(mw, 2))
                col2.metric("LogP", round(logp, 2))

                col3, col4 = st.columns(2)
                col3.metric("H-Bond Donors", hbd)
                col4.metric("H-Bond Acceptors", hba)

                violations = []

                if mw > 500:
                    violations.append("Molecular Weight exceeds 500")

                if logp > 5:
                    violations.append("LogP exceeds 5")

                if hbd > 5:
                    violations.append("H-Bond Donors exceed 5")

                if hba > 10:
                    violations.append("H-Bond Acceptors exceed 10")

                st.subheader("Lipinski Rule Results")

                if len(violations) == 0:
                    st.success("No Lipinski Rule violations found.")
                else:
                    st.warning(
                        f"{len(violations)} Lipinski Rule violation(s) found."
                    )

                    for item in violations:
                        st.write("⚠️", item)

                st.info(
                    "Educational result only. Lipinski rules do not "
                    "prove drug safety or effectiveness."
                )

            else:
                st.error("Drug not found in PubChem.")

        except Exception as e:
            st.error(f"Error: {e}")                       
elif page == "AI Research Assistant":

    st.header("🤖 AI Research Assistant")

    st.write("Pharmaceutical Educational Research Assistant")

    question = st.text_input(
    "Ask a Pharmaceutical Question",
    placeholder="Example: What is ADMET analysis?",
    key="research_question_input"
)

    if st.button("Get Answer"):

        if not question.strip():
            st.warning("Please enter a question.")

        else:
            topics = {
                "pharmacology": "Pharmacology is the study of drugs and their effects on living systems.",

                "admet": "ADMET stands for Absorption, Distribution, Metabolism, Excretion and Toxicity.",

                "molecular weight": "Molecular weight is the sum of the atomic masses of all atoms in a molecule.",

                "drug discovery": "Drug discovery is the process of identifying and developing potential new medicines.",

                "pharmacognosy": "Pharmacognosy is the study of medicines obtained from natural sources.",

                "pharmaceutics": "Pharmaceutics is the science of converting drugs into suitable dosage forms."
            }

            answer = None

            for topic, explanation in topics.items():
                if topic in question.lower():
                    answer = explanation
                    break

            if answer:
                st.success("Research Answer")
                st.write(answer)
            else:
                st.info("Topic not available. Try another pharmaceutical topic.")

            st.caption("Educational information only.")
elif page == "Advanced Drug Search":

    st.header("🔎 Advanced Drug Search")

    st.write("Search pharmaceutical compounds using PubChem.")

    drug_name = st.text_input("Enter Drug Name", "Aspirin", key="ai_predictor_input_2")

    if st.button("Search Drug"):

        if not drug_name.strip():
            st.warning("Please enter a drug name.")

        else:
            try:
                data = get_drug_data(drug_name.strip())

                if data:
                    st.success("Drug Found!")

                    st.subheader("Drug Information")

                    for key, value in data.items():
                        st.write(f"**{key}:** {value}")

                else:
                    st.error("Drug not found in PubChem.")

            except Exception as e:
                st.error(f"Search Error: {e}")

    st.caption("Educational research tool. Verify information with reliable sources.")

elif page == "Medicine Uses & Side Effects":

    import requests

    st.header("💊 Medicine Uses & Side Effects")
    st.caption("Medicine Information and Safety Research")

    st.markdown("""
    <div style="
        background:linear-gradient(120deg,#172554,#1e3a8a);
        padding:22px;
        border-radius:14px;
        border:1px solid #3b82f6;
    ">
        <h2 style="color:white;">Medicine Information Explorer 💊</h2>
        <p style="color:#dbeafe;">
            Explore medicine uses, side effects, warnings
            and pharmaceutical information.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    medicine_name = st.text_input(
        "Enter Medicine Name",
        placeholder="Example: Paracetamol",
        key="medicine_uses_search"
    )

    if st.button("🔍 Search Medicine", key="medicine_uses_button"):

        if not medicine_name.strip():

            st.warning("Please enter a medicine name.")

        else:

            with st.spinner("Searching medicine information..."):

                try:

                    url = "https://api.fda.gov/drug/label.json"

                    params = {
    "search": (
        f'openfda.brand_name:{medicine_name.strip()} '
        f'OR openfda.generic_name:{medicine_name.strip()} '
        f'OR {medicine_name.strip()}'
    ),
    "limit": 10
}

                    response = requests.get(
                        url,
                        params=params,
                        timeout=20
                    )

                    if response.status_code == 404:

                        st.warning(
                            "Medicine information not found in this database."
                        )

                    else:

                        response.raise_for_status()

                        data = response.json()
                        results = data.get("results", [])

                        if not results:

                            st.warning("No medicine records found.")
                        


                        else:

                            result = results[0]

                            openfda = result.get("openfda", {})

                            st.success("Medicine information found!")

                            st.subheader("💊 Medicine Details")

                            st.write(
                                "**Brand Name:**",
                                ", ".join(openfda.get("brand_name", []))
                                or "Not available"
                            )

                            st.write(
                                "**Generic Name:**",
                                ", ".join(openfda.get("generic_name", []))
                                or "Not available"
                            )

                            st.divider()

                            sections = [
                                ("🩺 Medical Uses", "indications_and_usage"),
                                ("🎯 Purpose", "purpose"),
                                ("⚙️ How It Works", "clinical_pharmacology"),
                                ("⚠️ Side Effects", "adverse_reactions"),
                                ("🚨 Serious Warnings", "boxed_warning"),
                                ("📋 Precautions", "precautions"),
                                ("⛔ Contraindications", "contraindications"),
                                ("🔄 Drug Interactions", "drug_interactions")
                            ]

                            for heading, field in sections:

                                content = result.get(field, [])

                                if isinstance(content, str):
                                    content = [content]

                                with st.expander(heading):

                                    if content:
                                        for item in content:
                                            st.write(item)
                                    else:
                                        st.info(
                                            "This information is not available "
                                            "in the retrieved label."
                                        )

                            st.caption(
                                "Source: US FDA openFDA Drug Label Database"
                            )

                except requests.exceptions.Timeout:

                    st.error("Request timed out. Please try again.")

                except requests.exceptions.RequestException as e:

                    st.error(f"Connection error: {e}")

                except Exception as e:

                    st.error(f"Unable to process information: {e}")

    st.divider()

    st.warning(
        "Educational research only. Drug labels may vary by country "
        "and product. Information is not a substitute for professional "
        "medical advice. Do not use this tool to decide whether to "
        "start, stop or change a medicine."
    )
elif page == "Generic vs Brand Comparison":

    import requests
    import pandas as pd

    st.header("⚖️ Generic vs Brand Comparison")
    st.caption("Compare medicine information using official FDA label data")

    col1, col2 = st.columns(2)

    with col1:
        brand_name = st.text_input(
            "Enter Brand Medicine Name",
            key="brand_comparison_input"
        )

    with col2:
        generic_name = st.text_input(
            "Enter Generic Medicine Name",
            key="generic_comparison_input"
        )

    if st.button("Compare Medicines", key="compare_medicines_button"):

        if not brand_name.strip() or not generic_name.strip():
            st.warning("Please enter both medicine names.")

        else:

            def get_medicine_info(name):
                url = "https://api.fda.gov/drug/label.json"

                params = {
                    "search": f'openfda.brand_name:"{name.strip()}" OR openfda.generic_name:"{name.strip()}"',
                    "limit": 1
                }

                try:
                    response = requests.get(
                        url,
                        params=params,
                        timeout=20
                    )

                    if response.status_code == 200:
                        data = response.json()
                        results = data.get("results", [])

                        if results:
                            return results[0]

                    return None

                except requests.RequestException:
                    return None

            with st.spinner("Fetching medicine information..."):

                brand_data = get_medicine_info(brand_name)
                generic_data = get_medicine_info(generic_name)

            if not brand_data and not generic_data:
                st.error("No medicine label information found.")

            else:

                def extract_info(data):
                    if not data:
                        return {
                            "Brand Name": "Not available",
                            "Generic Name": "Not available",
                            "Manufacturer": "Not available",
                            "Active Ingredients": "Not available",
                            "Dosage Form": "Not available",
                            "Route": "Not available"
                        }

                    fda = data.get("openfda", {})

                    def get_value(key):
                        values = fda.get(key, [])
                        return ", ".join(values) if values else "Not available"

                    return {
                        "Brand Name": get_value("brand_name"),
                        "Generic Name": get_value("generic_name"),
                        "Manufacturer": get_value("manufacturer_name"),
                        "Active Ingredients": get_value("substance_name"),
                        "Dosage Form": get_value("dosage_form"),
                        "Route": get_value("route")
                    }

                brand_info = extract_info(brand_data)
                generic_info = extract_info(generic_data)

                comparison = pd.DataFrame({
                    "Information": list(brand_info.keys()),
                    "Brand Medicine": list(brand_info.values()),
                    "Generic Medicine": list(generic_info.values())
                })

                st.success("Comparison completed!")

                st.dataframe(
                    comparison,
                    use_container_width=True,
                    hide_index=True
                )

                st.info(
                    "Educational research only. Similar ingredients or "
                    "label information do not establish therapeutic "
                    "equivalence or interchangeability. Consult a "
                    "qualified pharmacist or doctor."
                )

                st.caption("Source: US FDA openFDA drug label database.")

elif page == "Active Ingredient Analyzer":

    import requests

    st.header("🧪 Active Ingredient Analyzer")
    st.caption("Analyze Active Ingredients in Medicines")

    medicine_name = st.text_input(
        "Enter Medicine Name",
        placeholder="Example: Tylenol",
        key="active_ingredient_input"
    )

    if st.button(
        "🔍 Analyze Ingredients",
        key="active_ingredient_button"
    ):

        if not medicine_name.strip():

            st.warning("Please enter a medicine name.")

        else:

            url = "https://api.fda.gov/drug/label.json"

            params = {
                "search": (
                    f'openfda.brand_name:"{medicine_name.strip()}" '
                    f'OR openfda.generic_name:"{medicine_name.strip()}"'
                ),
                "limit": 5
            }

            try:

                with st.spinner("Analyzing medicine ingredients..."):

                    response = requests.get(
                        url,
                        params=params,
                        timeout=20
                    )

                if response.status_code == 200:

                    data = response.json()
                    results = data.get("results", [])

                    if results:

                        st.success("Medicine records found!")

                        for index, result in enumerate(results, start=1):

                            openfda = result.get("openfda", {})

                            st.subheader(f"💊 Medicine Record {index}")

                            ingredient_fields = [
                                ("Brand Name", "brand_name"),
                                ("Generic Name", "generic_name"),
                                ("Active Ingredient", "substance_name"),
                                ("Manufacturer", "manufacturer_name"),
                                ("Dosage Form", "dosage_form"),
                                ("Route", "route")
                            ]

                            for heading, field in ingredient_fields:

                                values = openfda.get(field, [])

                                st.write(
                                    f"**{heading}:** "
                                    + (
                                        ", ".join(values)
                                        if values
                                        else "Not available in this label"
                                    )
                                )

                            st.divider()

                        st.caption(
                            "Data Source: US FDA openFDA Drug Label Database"
                        )

                    else:

                        st.warning("No matching medicine records found.")

                else:

                    st.error("FDA database request failed.")

            except requests.exceptions.Timeout:

                st.error("Request timed out. Please try again.")

            except requests.exceptions.RequestException as e:

                st.error(f"Connection error: {e}")

            except ValueError:

                st.error("Unable to read FDA database response.")

    st.info(
        "Educational research only. Missing information does not mean "
        "that a medicine has no active ingredients. Verify information "
        "with an official product label or qualified pharmacist."
    )
elif page == "Drug Classification":

    import requests

    st.header("💊 Drug Classification")
    st.caption("Explore Medicine Categories and Pharmacological Classes")

    medicine_name = st.text_input(
        "Enter Medicine Name",
        placeholder="Example: Tylenol",
        key="drug_classification_input"
    )

    if st.button(
        "🔍 Classify Medicine",
        key="drug_classification_button"
    ):

        if not medicine_name.strip():

            st.warning("Please enter a medicine name.")

        else:

            url = "https://api.fda.gov/drug/label.json"

            params = {
                "search": (
                    f'openfda.brand_name:"{medicine_name.strip()}" '
                    f'OR openfda.generic_name:"{medicine_name.strip()}"'
                ),
                "limit": 5
            }

            try:

                with st.spinner("Finding drug classification..."):

                    response = requests.get(
                        url,
                        params=params,
                        timeout=20
                    )

                if response.status_code == 200:

                    data = response.json()
                    results = data.get("results", [])

                    if results:

                        st.success("Medicine records found!")

                        for index, result in enumerate(results, start=1):

                            openfda = result.get("openfda", {})

                            st.subheader(f"Medicine Record {index}")

                            fields = [
                                ("Brand Name", "brand_name"),
                                ("Generic Name", "generic_name"),
                                ("Active Ingredient", "substance_name"),
                                ("Manufacturer", "manufacturer_name"),
                                ("Pharmacological Class", "pharm_class_epc"),
                                ("Pharmacological Class (MoA)", "pharm_class_moa"),
                                ("Pharmacological Class (PE)", "pharm_class_pe"),
                                ("Pharmacological Class (CS)", "pharm_class_cs"),
                                ("Dosage Form", "dosage_form"),
                                ("Route", "route")
                            ]

                            for heading, field in fields:

                                values = openfda.get(field, [])

                                st.write(
                                    f"**{heading}:** "
                                    + (
                                        ", ".join(values)
                                        if values
                                        else "Not available in this label"
                                    )
                                )

                            st.divider()

                        st.caption(
                            "Source: US FDA openFDA Drug Label Database"
                        )

                    else:

                        st.warning("No matching medicine records found.")

                else:

                    st.error("FDA database request failed.")

            except requests.exceptions.Timeout:

                st.error("Request timed out. Please try again.")

            except requests.exceptions.RequestException as e:

                st.error(f"Connection error: {e}")

            except ValueError:

                st.error("Unable to read FDA database response.")

    st.info(
        "Educational research only. Classification fields may be "
        "missing from some labels. Missing information does not mean "
        "the medicine has no pharmacological classification."
    )
elif page == "FDA Label Viewer":

    import requests

    st.header("📄 FDA Label Viewer")
    st.caption("Explore medicine labeling information from the US FDA database")

    medicine_name = st.text_input(
        "Enter Brand or Generic Medicine Name",
        placeholder="Example: Tylenol",
        key="fda_label_input"
    )

    if st.button("🔍 Search FDA Label", key="fda_label_button"):

        if not medicine_name.strip():

            st.warning("Please enter a medicine name.")

        else:

            url = "https://api.fda.gov/drug/label.json"

            params = {
                "search": (
                    f'openfda.brand_name:"{medicine_name.strip()}" '
                    f'OR openfda.generic_name:"{medicine_name.strip()}"'
                ),
                "limit": 5
            }

            try:

                with st.spinner("Fetching FDA label information..."):

                    response = requests.get(
                        url,
                        params=params,
                        timeout=20
                    )

                if response.status_code == 200:

                    data = response.json()
                    results = data.get("results", [])

                    if results:

                        st.success("FDA label records found!")

                        label_fields = [
                            ("Indications and Usage", "indications_and_usage"),
                            ("Dosage and Administration", "dosage_and_administration"),
                            ("Boxed Warning", "boxed_warning"),
                            ("Warnings", "warnings"),
                            ("Warnings and Cautions", "warnings_and_cautions"),
                            ("Adverse Reactions", "adverse_reactions"),
                            ("Contraindications", "contraindications"),
                            ("Drug Interactions", "drug_interactions"),
                            ("Precautions", "precautions")
                        ]

                        for index, result in enumerate(results, start=1):

                            openfda = result.get("openfda", {})

                            st.subheader(f"📋 FDA Label Record {index}")

                            for heading, field in label_fields:

                                values = result.get(field, [])

                                if isinstance(values, str):
                                    values = [values]

                                with st.expander(heading):

                                    if values:
                                        for value in values:
                                            st.write(value)
                                    else:
                                        st.caption(
                                            "This section is not available "
                                            "in this database record."
                                        )

                            st.markdown("**Medicine Information**")

                            for heading, field in [
                                ("Brand Name", "brand_name"),
                                ("Generic Name", "generic_name"),
                                ("Manufacturer", "manufacturer_name"),
                                ("Active Ingredient", "substance_name"),
                                ("Dosage Form", "dosage_form"),
                                ("Route", "route")
                            ]:

                                values = openfda.get(field, [])

                                st.write(
                                    f"**{heading}:** "
                                    + (
                                        ", ".join(values)
                                        if values
                                        else "Not available"
                                    )
                                )

                            st.divider()

                        st.caption(
                            "Source: US FDA openFDA Drug Label Database"
                        )

                    else:

                        st.warning("No matching FDA label records found.")

                else:

                    st.error("FDA database request failed.")

            except requests.exceptions.Timeout:

                st.error("Request timed out. Please try again.")

            except requests.exceptions.RequestException:

                st.error("Connection error. Please check your internet.")

            except ValueError:

                st.error("Unable to read the FDA database response.")

    st.info(
        "Educational research only. Missing label sections do not mean "
        "that a medicine has no warnings or side effects. FDA label "
        "information may differ from products marketed in India. "
        "Do not use this viewer to make medicine-related decisions."
    )
elif page == "Medicine Safety Report":

    import requests

    st.header("📋 Medicine Safety Report")
    st.caption("Generate an educational report from US FDA label data")

    medicine_name = st.text_input(
        "Enter Medicine Name",
        placeholder="Example: Tylenol",
        key="safety_report_input"
    )

    if st.button(
        "Generate Safety Report",
        key="safety_report_button"
    ):

        if not medicine_name.strip():

            st.warning("Please enter a medicine name.")

        else:

            url = "https://api.fda.gov/drug/label.json"

            params = {
                "search": (
                    f'openfda.brand_name:"{medicine_name.strip()}" '
                    f'OR openfda.generic_name:"{medicine_name.strip()}"'
                ),
                "limit": 1
            }

            try:

                with st.spinner("Generating medicine safety report..."):

                    response = requests.get(
                        url,
                        params=params,
                        timeout=20
                    )

                if response.status_code == 200:

                    data = response.json()
                    results = data.get("results", [])

                    if results:

                        result = results[0]
                        openfda = result.get("openfda", {})

                        report_sections = [
                            ("Warnings", "warnings"),
                            ("Boxed Warning", "boxed_warning"),
                            ("Contraindications", "contraindications"),
                            ("Adverse Reactions", "adverse_reactions"),
                            ("Drug Interactions", "drug_interactions"),
                            ("Precautions", "precautions"),
                            ("Warnings and Cautions", "warnings_and_cautions")
                        ]

                        report = []
                        report.append("PHARMAAI - MEDICINE SAFETY REPORT")
                        report.append("=" * 45)
                        report.append(f"Medicine: {medicine_name}")
                        report.append("Source: US FDA openFDA Drug Label Database")
                        report.append("")

                        for heading, field in [
                            ("Brand Name", "brand_name"),
                            ("Generic Name", "generic_name"),
                            ("Manufacturer", "manufacturer_name"),
                            ("Active Ingredient", "substance_name"),
                            ("Dosage Form", "dosage_form"),
                            ("Route", "route")
                        ]:

                            values = openfda.get(field, [])

                            report.append(
                                f"{heading}: "
                                + (
                                    ", ".join(values)
                                    if values
                                    else "Not available"
                                )
                            )

                        report.append("")
                        report.append("SAFETY INFORMATION")
                        report.append("=" * 45)

                        st.success("Safety report generated!")

                        for heading, field in report_sections:

                            values = result.get(field, [])

                            if isinstance(values, str):
                                values = [values]

                            st.subheader(heading)

                            if values:

                                for value in values:
                                    st.write(value)
                                    report.append(f"\n{heading}:\n{value}")

                            else:

                                st.caption("Not available in this FDA record.")
                                report.append(
                                    f"\n{heading}: Not available in this FDA record."
                                )

                        report.append("")
                        report.append(
                            "DISCLAIMER: Educational research only. "
                            "Missing information does not mean absence of risk. "
                            "This report is not a medical recommendation."
                        )

                        report_text = "\n".join(report)

                        st.download_button(
                            "⬇️ Download Safety Report",
                            data=report_text,
                            file_name="PharmaAI_Medicine_Safety_Report.txt",
                            mime="text/plain",
                            key="download_safety_report"
                        )

                    else:

                        st.warning("No matching FDA label record found.")

                else:

                    st.error("FDA database request failed.")

            except requests.exceptions.Timeout:

                st.error("Request timed out. Please try again.")

            except requests.exceptions.RequestException:

                st.error("Connection error. Check your internet.")

            except ValueError:

                st.error("Unable to read FDA database response.")

    st.info(
        "Educational research only. This report does not determine "
        "whether a medicine is safe for an individual. Do not use it "
        "to make medicine-related decisions."
    )
elif page == "Molecular Docking Visualization":

    st.header("🧬 Molecular Docking Visualization")

    st.write("Educational 3D molecular structure visualization.")

    drug_name = st.text_input(
        "Enter Drug Name",
        "Aspirin",
        key="docking_drug_input"
    )

    if st.button("Generate 3D Structure", key="docking_3d_button"):

        try:
            data = get_drug_data(drug_name)

            if data:
                smiles = (
                    data["Molecule"].GetProp("_Name")
                    if data["Molecule"].HasProp("_Name")
                    else None
                )

                if not smiles:
                    from rdkit import Chem
                    smiles = Chem.MolToSmiles(data["Molecule"])

                image_data = generate_3d_image(smiles)

                st.success("3D Structure Generated!")

                st.image(
                    image_data,
                    caption=data["Name"] + " - 3D Molecular Structure",
                    use_container_width=True
                )

            else:
                st.warning("Drug not found in PubChem.")

        except Exception as e:
            st.error(f"3D Generation Error: {e}")

    st.caption("Educational visualization only — not molecular docking results.")

elif page == "Protein Structure Viewer":

    import py3Dmol
    import streamlit.components.v1 as components

    st.header("🧬 Protein Structure Viewer")

    st.write("Visualize protein 3D structures using PDB files.")

    uploaded_file = st.file_uploader(
        "Upload Protein PDB File",
        type=["pdb"],
        key="protein_pdb_upload"
    )

    if uploaded_file is not None:

        protein_data = uploaded_file.getvalue()

        st.success("PDB File Uploaded Successfully!")

        st.download_button(
            "Download PDB File",
            data=protein_data,
            file_name=uploaded_file.name,
            mime="chemical/x-pdb"
        )

        protein_text = protein_data.decode(
            "utf-8", errors="replace"
        )

        st.subheader("🧬 3D Protein Structure")

        view = py3Dmol.view(width=800, height=500)

        view.addModel(protein_text, "pdb")
        view.setStyle({"cartoon": {"color": "spectrum"}})
        view.zoomTo()

        html_code = view._make_html()

        html_code = html_code.replace(
            "https://cdn.jsdelivr.net/npm/3dmol@3.0.0/build/3Dmol-min.js",
            "https://3dmol.org/build/3Dmol-min.js"
        )

        components.html(
            html_code,
            height=520,
            scrolling=False
        )

        st.subheader("Protein File Preview")

        st.code(
            protein_text[:5000],
            language="text"
        )

    st.caption("Educational research prototype — not for clinical use.")
elif page == "Chemical Reaction Analyzer":

    from rdkit import Chem
    from rdkit.Chem import Draw

    st.header("⚗️ Chemical Reaction Analyzer")

    st.write("Educational analysis of chemical reactions.")

    reaction_smiles = st.text_input(
        "Enter Reaction SMILES",
        "CCO.O=O>>CC=O.O",
        key="reaction_smiles_input"
    )

    if st.button("Analyze Reaction", key="reaction_analyze_button"):

        try:
            if ">>" not in reaction_smiles:
                st.warning("Please enter valid reaction SMILES.")

            else:
                reactants_text, products_text = reaction_smiles.split(">>")

                reactants = [
                    Chem.MolFromSmiles(item)
                    for item in reactants_text.split(".")
                ]

                products = [
                    Chem.MolFromSmiles(item)
                    for item in products_text.split(".")
                ]

                if (
                    not reactants_text.strip()
                    or not products_text.strip()
                    or any(mol is None for mol in reactants + products)
                ):
                    st.error("Invalid reaction SMILES.")

                else:
                    st.success("Reaction SMILES parsed successfully!")

                    col1, col2 = st.columns(2)

                    with col1:
                        st.subheader("Reactants")
                        for mol in reactants:
                            st.image(Draw.MolToImage(mol))

                    with col2:
                        st.subheader("Products")
                        for mol in products:
                            st.image(Draw.MolToImage(mol))

                    st.info(
                        "This tool parses and displays molecular structures. "
                        "It does not verify reaction mechanisms or predict "
                        "experimental outcomes."
                    )

        except Exception as e:
            st.error(f"Reaction Analysis Error: {e}")

    st.caption("Educational research prototype — not for clinical use.")
elif page == "Molecular Analytics":

    st.header("📊 Molecular Analytics")
    st.write("Drug Molecular Properties Dashboard")

    drug_names = st.text_input(
        "Enter Drug Names (comma separated)",
        "Aspirin, Paracetamol, Ibuprofen"
    )

    if st.button("Generate Analytics"):

        try:
            names = [name.strip() for name in drug_names.split(",") if name.strip()]

            results = []

            for name in names:
                data = get_drug_data(name)

                if data:
                    results.append({
                        "Drug": data["Name"],
                        "Molecular Weight": data["Molecular Weight"],
                        "LogP": data["LogP"],
                        "TPSA": data["TPSA"],
                        "H-Bond Donors": data["H-Bond Donors"],
                        "H-Bond Acceptors": data["H-Bond Acceptors"]
                    })

            if results:

                df = pd.DataFrame(results)

                st.success("Analytics Generated!")

                st.subheader("Molecular Data")
                st.dataframe(df, use_container_width=True)

                st.subheader("Molecular Weight")
                st.bar_chart(df.set_index("Drug")["Molecular Weight"])

                st.subheader("LogP Comparison")
                st.bar_chart(df.set_index("Drug")["LogP"])

                st.subheader("TPSA Comparison")
                st.bar_chart(df.set_index("Drug")["TPSA"])

                st.subheader("Hydrogen Bond Analysis")
                st.bar_chart(
                    df.set_index("Drug")[[
                        "H-Bond Donors",
                        "H-Bond Acceptors"
                    ]]
                )

            else:
                st.warning("No valid drug data found.")

        except Exception as e:
            st.error(f"Error: {e}")

elif page == "ADMET Analysis":

    st.header("🧬 ADMET Analysis")

    st.write(
        "Educational analysis of Absorption, Distribution, "
        "Metabolism, Excretion and Toxicity."
    )

    drug_name = st.text_input(
        "Enter Compound Name",
        "Aspirin",
        key="admet_drug_input"
    )

    if st.button("Analyze ADMET Properties", key="admet_analyze"):

        if not drug_name.strip():
            st.warning("Please enter a compound name.")

        else:
            try:
                data = get_drug_data(drug_name.strip())

                if data:
                    st.success("Molecular Data Retrieved!")

                    st.subheader("Molecular Properties")

                    col1, col2, col3 = st.columns(3)

                    col1.metric("Molecular Weight", data["Molecular Weight"])
                    col2.metric("LogP", data["LogP"])
                    col3.metric("TPSA", data["TPSA"])

                    st.subheader("ADMET Overview")

                    st.write("**Absorption:** Not experimentally evaluated.")
                    st.write("**Distribution:** Not experimentally evaluated.")
                    st.write("**Metabolism:** Not experimentally evaluated.")
                    st.write("**Excretion:** Not experimentally evaluated.")
                    st.write("**Toxicity:** Not experimentally evaluated.")

                    st.info(
                        "This prototype retrieves molecular descriptors only. "
                        "Validated ADMET prediction models and experimental "
                        "data are not integrated."
                    )

                else:
                    st.warning("Compound not found in PubChem.")

            except Exception as e:
                st.error(f"ADMET Analysis Error: {e}")

    st.caption("Educational research prototype — not for clinical use.")
elif page == "PDF Report Generator":

    from io import BytesIO
    from datetime import datetime
    from reportlab.platypus import (
        SimpleDocTemplate,
        Paragraph,
        Spacer,
        Table
    )
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4

    st.header("📄 PharmaAI PDF Report Generator")

    st.write("Generate professional pharmaceutical research reports.")

    drug_name = st.text_input(
        "Enter Drug Name",
        "Aspirin",
        key="pdf_report_drug_name"
    )

    if st.button("Generate PDF Report", key="generate_pdf_report"):

        try:
            data = get_drug_data(drug_name.strip())

            if data:

                buffer = BytesIO()

                pdf = SimpleDocTemplate(
                    buffer,
                    pagesize=A4,
                    rightMargin=40,
                    leftMargin=40,
                    topMargin=40,
                    bottomMargin=40
                )

                styles = getSampleStyleSheet()
                content = []

                content.append(
                    Paragraph("PharmaAI Research Report", styles["Title"])
                )

                content.append(Spacer(1, 12))

                content.append(
                    Paragraph(
                        "AI-Based Drug Discovery and Virtual Screening System",
                        styles["Normal"]
                    )
                )

                content.append(Spacer(1, 15))

                content.append(
                    Paragraph(
                        f"<b>Search Name:</b> {drug_name.strip()}",
                        styles["Normal"]
                    )
                )

                content.append(
                    Paragraph(
                        f"<b>Compound Name:</b> {data['Name']}",
                        styles["Normal"]
                    )
                )

                content.append(
                    Paragraph(
                        f"<b>Report Date:</b> {datetime.now().strftime('%d-%m-%Y %H:%M')}",
                        styles["Normal"]
                    )
                )

                content.append(Spacer(1, 20))

                table_data = [
                    ["Molecular Property", "Value"],
                    ["Formula", data["Formula"]],
                    ["Molecular Weight", str(data["Molecular Weight"])],
                    ["LogP", str(data["LogP"])],
                    ["TPSA", str(data["TPSA"])],
                    ["H-Bond Donors", str(data["H-Bond Donors"])],
                    ["H-Bond Acceptors", str(data["H-Bond Acceptors"])]
                ]

                table = Table(
                    table_data,
                    colWidths=[220, 220]
                )

                table.setStyle([
                    ("BACKGROUND", (0, 0), (-1, 0), colors.darkblue),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.7, colors.grey),
                    ("PADDING", (0, 0), (-1, -1), 9),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE")
                ])

                content.append(table)
                content.append(Spacer(1, 25))

                content.append(
                    Paragraph(
                        "<b>Disclaimer:</b> This report is generated "
                        "for educational and research purposes only. "
                        "Molecular descriptors do not establish drug "
                        "safety, toxicity, clinical effectiveness or "
                        "treatment suitability.",
                        styles["Normal"]
                    )
                )

                pdf.build(content)

                st.success("Professional PDF Report Generated!")

                st.download_button(
                    "📥 Download PharmaAI PDF Report",
                    data=buffer.getvalue(),
                    file_name="PharmaAI_Drug_Report.pdf",
                    mime="application/pdf"
                )

            else:
                st.warning("Drug not found in PubChem.")

        except Exception as e:
            st.error(f"PDF Generation Error: {e}")
elif page == "Molecular Similarity Search":

    from rdkit import DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    st.header("🧬 Molecular Similarity Search")

    st.write("Compare the structural similarity of two drug molecules.")

    col1, col2 = st.columns(2)

    with col1:
        drug1 = st.text_input(
            "First Drug",
            "Aspirin",
            key="similarity_drug1"
        )

    with col2:
        drug2 = st.text_input(
            "Second Drug",
            "Ibuprofen",
            key="similarity_drug2"
        )

    if st.button("Compare Molecules"):

        try:
            data1 = get_drug_data(drug1)
            data2 = get_drug_data(drug2)

            if data1 and data2:

                generator = rdFingerprintGenerator.GetMorganGenerator(
                    radius=2
                )

                fp1 = generator.GetFingerprint(data1["Molecule"])
                fp2 = generator.GetFingerprint(data2["Molecule"])

                similarity = DataStructs.TanimotoSimilarity(fp1, fp2)

                st.success("Comparison Complete!")
                st.subheader("Molecular Structure Comparison")

                col1, col2 = st.columns(2)

                with col1:
                    st.write("**" + data1["Name"] + "**")
                    st.image(Draw.MolToImage(data1["Molecule"]))

                with col2:
                    st.write("**" + data2["Name"] + "**")
                    st.image(Draw.MolToImage(data2["Molecule"]))

                st.metric(
                    "Structural Similarity",
                    f"{similarity * 100:.2f}%"
                )
                st.subheader("Molecular Properties Comparison")

                comparison_data = {
                    "Property": [
                        "Molecular Weight",
                        "LogP",
                        "TPSA",
                        "H-Bond Donors",
                        "H-Bond Acceptors"
                    ],
                    data1["Name"]: [
                        data1["Molecular Weight"],
                        data1["LogP"],
                        data1["TPSA"],
                        data1["H-Bond Donors"],
                        data1["H-Bond Acceptors"]
                    ],
                    data2["Name"]: [
                        data2["Molecular Weight"],
                        data2["LogP"],
                        data2["TPSA"],
                        data2["H-Bond Donors"],
                        data2["H-Bond Acceptors"]
                    ]
                }

                st.dataframe(comparison_data, use_container_width=True)

                st.info(
                    "This score measures molecular fingerprint similarity, "
                    "not drug effectiveness or safety."
                )

            else:
                st.warning("One or both drugs were not found in PubChem.")

        except Exception as e:
            st.error(f"Error: {e}")
elif page == "Virtual Screening":

    st.header("🔬 Virtual Screening")

    st.write(
        "Educational molecular screening demonstration using PubChem data."
    )

    drug_list = st.text_area(
        "Enter Drug Names (one per line)",
        "Aspirin\nIbuprofen\nParacetamol",
        key="virtual_screening_input"
    )

    if st.button("Start Virtual Screening"):

        drugs = [
            name.strip()
            for name in drug_list.split("\n")
            if name.strip()
        ]

        results = []

        with st.spinner("Searching molecular compounds..."):

            for name in drugs:

                try:
                    data = get_drug_data(name)

                    if data:
                        results.append({
                            "Drug": data["Name"],
                            "Molecular Weight": data["Molecular Weight"],
                            "LogP": data["LogP"],
                            "TPSA": data["TPSA"]
                        })

                except Exception:
                    continue

        if results:

            st.success(f"{len(results)} compounds found!")

            st.dataframe(results, use_container_width=True)

            st.info(
                "Educational demonstration only. "
                "This is not validated biological screening or drug discovery."
            )

        else:
            st.warning("No compounds found. Please check drug names.")
elif page == "Drug Database":

    st.header("💊 PharmaAI Drug Database")

    st.write("Search pharmaceutical compounds using PubChem.")

    search_name = st.text_input(
        "Search Drug Name",
        "Aspirin",
        key="drug_database_search"
    )

    if st.button("Search Database", key="search_drug_database"):

        try:
            data = get_drug_data(search_name)

            if data:
                st.success("Compound Found!")
                st.subheader(data["Name"])

                col1, col2, col3 = st.columns(3)

                col1.metric("Molecular Weight", data["Molecular Weight"])
                col2.metric("LogP", data["LogP"])
                col3.metric("TPSA", data["TPSA"])

                st.write("Molecular Formula:", data["Formula"])
                st.write("H-Bond Donors:", data["H-Bond Donors"])
                st.write("H-Bond Acceptors:", data["H-Bond Acceptors"])

                st.subheader("Molecular Structure")
                st.success("CSV Download Section Reached")
                st.image(Draw.MolToImage(data["Molecule"]))

                csv_data = (
                    "Drug Name,Formula,Molecular Weight,LogP,TPSA\n"
                    f"{data['Name']},{data['Formula']},"
                    f"{data['Molecular Weight']},{data['LogP']},"
                    f"{data['TPSA']}"
                )

                st.download_button(
                    label="📥 Download Drug Data (CSV)",
                    data=csv_data,
                    file_name="PharmaAI_Drug_Database.csv",
                    mime="text/csv",
                    key="drug_database_csv"
                )   

            else:
                st.warning("Drug not found in PubChem.")

        except Exception as e:
            st.error(f"Error: {e}") 
elif page == "About Project":

    st.header("About PharmaAI")

    st.write("""
    PharmaAI is an educational Python project combining
    molecular information retrieval, cheminformatics,
    molecular visualization and a demonstration ML model.
    """)

    st.subheader("Technologies Used")

    st.markdown("""
    - Python
    - Streamlit
    - RDKit
    - PubChemPy
    - Pandas and NumPy
    - Scikit-learn
    """)

    st.subheader("Important Limitation")

    st.warning(
        "The virtual screening model is trained on synthetic example data. "
        "It is not validated for real drug discovery or clinical decisions."
    )

st.sidebar.divider()
st.sidebar.caption("PharmaAI | Educational Project")

   
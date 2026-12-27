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
page = st.sidebar.radio (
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
    ]
)
page = st.session_state.get("selected_page", page)


# Header
st.title("💊 PharmaAI")
st.subheader("AI-Based Drug Discovery and Virtual Screening System")
st.caption("Molecular information and educational computational screening")
 
if page == "Dashboard":
    st.markdown("""
    <div class="topbar">
        <h2>💊 PharmaAI</h2>
        <span>🔍 Pharmaceutical Intelligence | 👤 Researcher</span>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("""
<style>
    .block-container {
        padding-top: 1rem;
        max-width: 100%;
    }

    .topbar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        background: linear-gradient(90deg, #071a3b, #102d60);
        border: 1px solid #2458a5;
        border-radius: 14px;
        padding: 15px 22px;
        margin-bottom: 20px;
    }

    .topbar h2 {
        color: #35c7ff;
        margin: 0;
    }

    .topbar span {
        color: #dbeafe;
        font-size: 15px;
    }
</style>
""", unsafe_allow_html=True)
    st.markdown("""
<style>
    .block-container {
        padding-top: 1rem;
        max-width: 100%;
    }

    .topbar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        background: linear-gradient(90deg, #071a3b, #102d60);
        border: 1px solid #2458a5;
        border-radius: 14px;
        padding: 15px 22px;
        margin-bottom: 20px;
    }

    .topbar h2 {
        color: #35c7ff;
        margin: 0;
    }

    .topbar span {
        color: #dbeafe;
        font-size: 15px;
    }
</style>
""", unsafe_allow_html=True)

    st.markdown("""
<style>
.stat {
    background: linear-gradient(135deg, #101d42, #102d62);
    border: 1px solid #2455a0;
    border-radius: 14px;
    padding: 17px;
    text-align: center;
    color: white;
    margin-bottom: 15px;
}

.stat h2 {
    color: #35c7ff;
    margin: 0;
}

.feature {
    background: linear-gradient(145deg, #071a3b, #102d60);
    border: 1px solid #2458a5;
    border-radius: 14px;
    padding: 16px;
    min-height: 145px;
    margin-bottom: 12px;
    color: white;
}

.feature h3 {
    color: #48caff;
    font-size: 19px;
}

.feature p {
    color: #dbeafe;
    font-size: 14px;
}

.activity {
    background: #081936;
    border: 1px solid #2458a5;
    border-radius: 15px;
    padding: 18px;
    color: white;
}
</style>
""", unsafe_allow_html=True)


    st.markdown("""
    <div class="hero">
        <h1>Pharma<span style="color:#32caff;">AI</span></h1>
        <h2>Discover &nbsp; • &nbsp; Analyze &nbsp; • &nbsp; Innovate</h2>
        <p>Your Intelligent Partner in Pharmaceutical Research</p>
        <p>💊 AI-Powered Pharmaceutical Research Platform</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 📊 PharmaAI Overview")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.markdown("""
        <div class="stat">
        <h2>19</h2>
        <b>Project Modules</b>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="stat">
        <h2>RDKit</h2>
        <b>Molecular Toolkit</b>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="stat">
        <h2>Python</h2>
        <b>Core Technology</b>
        </div>
        """, unsafe_allow_html=True)

    with c4:
        st.markdown("""
        <div class="stat">
        <h2>3D</h2>
        <b>Molecular Viewer</b>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### 🧬 Explore PharmaAI Features")

    left, right = st.columns([3, 1])

    with left:
        features = [
            ("Drug Analysis", "💊", "Explore drug properties."),
            ("Compound Comparison", "🧪", "Compare compounds."),
            ("3D Molecular Viewer", "🔬", "View 3D structures."),
            ("AI Drug Predictor", "🧠", "Explore drug properties."),
            ("Drug Interaction Checker", "💉", "Interaction information."),
            ("Toxicity Prediction", "☣️", "Toxicity concepts."),
            ("ADMET Analysis", "🧫", "ADMET properties."),
            ("Molecular Analytics", "📊", "Molecular data."),
            ("PDF Report Generator", "📄", "Generate reports."),
            ("Drug Database", "🗄️", "Search drug information."),
            ("Molecular Similarity Search", "🔍", "Compare structures."),
            ("Virtual Screening", "⚗️", "Screen compounds."),
            ("SMILES to 3D Molecular Structure", "⚛️", "Create structures."),
            ("Functional Group Detector", "🧬", "Identify groups."),
            ("Lipinski Rule Checker", "💊", "Check drug-likeness."),
            ("AI Research Assistant", "🤖", "Research topics."),
            ("Advanced Drug Search", "🔎", "Advanced search.")
        ]

        for i in range(0, len(features), 4):
            cols = st.columns(4)

            for col, (name, icon, description) in zip(cols, features[i:i+4]):
                with col:
                    st.markdown(f"""
                    <div class="feature">
                        <div style="font-size:45px;text-align:center;">{icon}</div>
                        <h3>{name}</h3>
                        <p>{description}</p>
                    </div>
                    """, unsafe_allow_html=True)

                    if st.button(f"Open {name}", key=f"open_{i}_{name}"):
                        st.session_state.selected_page = name
                        st.rerun()

    with right:
        st.markdown("""
        <div class="activity">
            <h3>🕒 Recent Activity</h3>
            <p>🟢 Drug Analysis</p>
            <p>🔵 Virtual Screening</p>
            <p>🟡 Molecular Analytics</p>
            <p>🟣 Drug Database</p>
            <hr>
            <h3>🚀 Start Exploring</h3>
            <p>Discover pharmaceutical research tools.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="hero" style="text-align:center; margin-top:15px;">
        <h2>PharmaAI – Revolutionizing Pharmaceutical Research</h2>
        <p>With the Power of Artificial Intelligence</p>
    </div>
    """, unsafe_allow_html=True)

    st.warning(
        "PharmaAI is an educational research platform. "
        "Its demonstration features are not clinically validated."
    )
elif page == "Drug Analysis":
  st.header("Drug Analysis")
drug_name = st.text_input("Enter Drug Name", key="drug_analysis_input")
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
elif page == "AI Drug Predictor":

    st.header("🤖 AI Drug Predictor")
    st.write("Educational molecular property analysis")

    drug_name = st.text_input("Enter Drug Name", "Aspirin", key="ai_predictor_input_2")

    if st.button("Predict Drug Properties", key="ai_drug_predict_btn"):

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
                    "This page currently displays molecular properties. "
                    "A scientifically validated prediction model "
                    "has not yet been integrated."
                )

            else:
                st.warning("Drug not found.")

        except Exception as e:
            st.error(f"Error: {e}")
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

   
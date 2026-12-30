import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.lines as mlines

# Impostazione della pagina Streamlit
st.set_page_config(page_title="Biomodellazione 3D: Autofagia & Onde Cerebrali", layout="wide")

st.title("🧠 Modello di Simulazione Multidimensionale dell'Autofagia e delle Onde Cerebrali")
st.markdown("""
Benvenuto in questa applicazione interattiva di biomodellazione. Questo strumento simula in tempo reale 
come l'attività autofagica, il fattore di prestazione cellulare ($K$) e gli spettri EEG delle onde cerebrali 
(Alfa, Beta, Theta) rispondono a stimoli biologici e cognitivi.
""")

# Sidebar per i controlli interattivi
st.sidebar.header("⚙️ Parametri di Controllo")

st.sidebar.subheader("1. Simulazione Cellulare (Autofagia e Fattore K)")
stress_sim = st.sidebar.slider("Stress Cellulare Target (%)", 0, 100, 50)
nutr_sim = st.sidebar.slider("Disponibilità Nutrienti Target (%)", 0, 100, 30)

st.sidebar.subheader("2. Simulazione EEG (Onde Cerebrali)")
affat_sim = st.sidebar.slider("Affaticamento Mentale Target (%)", 0, 100, 40)
flusso_sim = st.sidebar.slider("Flusso Autofagico Neuronale Target (%)", 0, 100, 70)

# --- MODELLO 1: AUTOFAGIA E FATTORE K ---
st.header("🔬 1. Autofagia e Fattore K di Prestazione Cellulare")

# Creazione griglia dati
stress_range = np.linspace(0, 100, 50)
nutrienti_range = np.linspace(0, 100, 50)
Stress, Nutrienti = np.meshgrid(stress_range, nutrienti_range)

def calcola_autofagia_3d(S, N):
    attivazione = S * 1.2 + (100 - N) * 0.8
    return 100 / (1 + np.exp(-(attivazione - 60) / 15))

def calcola_fattore_k_3d(A, S):
    base_performance = 100 - 0.5 * S
    ottimo_autofagia = np.exp(-((A - 70) ** 2) / (2 * (25 ** 2)))
    fattore_k = base_performance * (0.3 + 0.7 * ottimo_autofagia)
    return np.clip(fattore_k, 0, 100)

Autofagia = calcola_autofagia_3d(Stress, Nutrienti)
Fattore_K = calcola_fattore_k_3d(Autofagia, Stress)

# Visualizzazione Grafica 3D (Autofagia & K)
fig1 = plt.figure(figsize=(16, 7))

# Subplot Autofagia
ax1 = fig1.add_subplot(1, 2, 1, projection='3d')
surf1 = ax1.plot_surface(Stress, Nutrienti, Autofagia, cmap='viridis', edgecolor='none', alpha=0.9)
ax1.set_title("Superficie dell'Autofagia (%)", fontsize=12, fontweight='bold', pad=10)
ax1.set_xlabel('Stress (%)')
ax1.set_ylabel('Nutrienti (%)')
ax1.set_zlabel('Autofagia (%)')
# Evidenzia punto selezionato
val_autofagia_sel = calcola_autofagia_3d(stress_sim, nutr_sim)
ax1.scatter(stress_sim, nutr_sim, val_autofagia_sel, color='red', s=100, label='Stato Attuale', zorder=5)
fig1.colorbar(surf1, ax=ax1, shrink=0.5, aspect=10)

# Subplot Fattore K
ax2 = fig1.add_subplot(1, 2, 2, projection='3d')
surf2 = ax2.plot_surface(Stress, Nutrienti, Fattore_K, cmap='plasma', edgecolor='none', alpha=0.9)
ax2.set_title("Superficie del Fattore K (%)", fontsize=12, fontweight='bold', pad=10)
ax2.set_xlabel('Stress (%)')
ax2.set_ylabel('Nutrienti (%)')
ax2.set_zlabel('Fattore K (%)')
# Evidenzia punto selezionato
val_k_sel = calcola_fattore_k_3d(val_autofagia_sel, stress_sim)
ax2.scatter(stress_sim, nutr_sim, val_k_sel, color='cyan', s=100, label='Stato Attuale', zorder=5)
fig1.colorbar(surf2, ax=ax2, shrink=0.5, aspect=10)

ax1.view_init(elev=25, azim=-125)
ax2.view_init(elev=25, azim=-125)

st.pyplot(fig1)

# Metriche interattive
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Stress Cellulare Selezionato", f"{stress_sim}%")
with col2:
    st.metric("Autofagia Risultante", f"{val_autofagia_sel:.1f}%")
with col3:
    st.metric("Fattore K di Performance", f"{val_k_sel:.1f}%")

st.markdown("""
### Parametri Biologici Integrati:
* **Nutrienti (Stato Energetico):** La carenza nutrizionale inattiva **mTORC1** (freno dell'autofagia) e attiva **AMPK**, avviando il riciclo cellulare.
* **Stress Ossidativo (ROS) / ER Stress:** Stimolano l'autofagia per eliminare organelli e proteine danneggiate.
* **Fattore K:** Rappresenta la vitalità e l'efficienza della cellula. Troppo stress distrugge la cellula, mentre un'autofagia controllata (ottimale intorno al 70%) ne ottimizza il recupero biologico.
""")

# --- MODELLO 2: SPETTRO ONDE CEREBRALI ---
st.write("---")
st.header("🧠 2. Flusso Autofagico, Affaticamento e Onde Cerebrali (Alfa, Beta, Theta)")

# Griglia per EEG
flusso_range = np.linspace(0, 100, 50)
affat_range = np.linspace(0, 100, 50)
Flusso, Affaticamento = np.meshgrid(flusso_range, affat_range)

def calcola_spettro_onde(F, Aff):
    alfa = 70 * np.exp(- (Aff ** 2) / (2 * (40 ** 2))) * (0.3 + 0.7 * (F / 100.0))
    beta = (40 + 0.4 * Aff) * (1.2 - 0.4 * (F / 100.0))
    theta = 60 * (F / 100.0) * (Aff / 100.0) + 10
    return np.clip(alfa, 0, 100), np.clip(beta, 0, 100), np.clip(theta, 0, 100)

Alfa, Beta, Theta = calcola_spettro_onde(Flusso, Affaticamento)

# Grafico 3D Onde Cerebrali
fig2 = plt.figure(figsize=(12, 8))
ax3 = fig2.add_subplot(1, 1, 1, projection='3d')

surf_alfa = ax3.plot_surface(Flusso, Affaticamento, Alfa, cmap='Blues', edgecolor='none', alpha=0.5)
surf_beta = ax3.plot_surface(Flusso, Affaticamento, Beta, cmap='Reds', edgecolor='none', alpha=0.5)
surf_theta = ax3.plot_surface(Flusso, Affaticamento, Theta, cmap='Greens', edgecolor='none', alpha=0.5)

# Calcolo valori correnti e punto nello spazio 3D
a_sel, b_sel, t_sel = calcola_spettro_onde(flusso_sim, affat_sim)
ax3.scatter(flusso_sim, affat_sim, a_sel, color='darkblue', s=120, zorder=10, label='Punto Alfa Corrente')
ax3.scatter(flusso_sim, affat_sim, b_sel, color='darkred', s=120, zorder=10, label='Punto Beta Corrente')
ax3.scatter(flusso_sim, affat_sim, t_sel, color='darkgreen', s=120, zorder=10, label='Punto Theta Corrente')

ax3.set_title('Mappa 3D delle Onde Cerebrali: Alfa (Blu), Beta (Rosso), Theta (Verde)', fontsize=14, fontweight='bold', pad=20)
ax3.set_xlabel('Flusso Autofagico (%)')
ax3.set_ylabel('Affaticamento Mentale (%)')
ax3.set_zlabel('Intensità Onde (%)')

# Legenda manuale per superfici 3D
blue_patch = mlines.Line2D([], [], color='blue', label='Onde Alfa (Focus/Relax)')
red_patch = mlines.Line2D([], [], color='red', label='Onde Beta (Stress/Attività)')
green_patch = mlines.Line2D([], [], color='green', label='Onde Theta (Rigenerazione/Sonno)')
ax3.legend(handles=[blue_patch, red_patch, green_patch], loc='upper left')

ax3.view_init(elev=20, azim=-120)
st.pyplot(fig2)

# Metriche interattive Onde Cerebrali
col_a, col_b, col_t = st.columns(3)
with col_a:
    st.metric("Potenza Onde Alfa (α)", f"{a_sel:.1f}%")
with col_b:
    st.metric("Potenza Onde Beta (β)", f"{b_sel:.1f}%")
with col_t:
    st.metric("Potenza Onde Theta (θ)", f"{t_sel:.1f}%")

st.markdown("""
### Analisi Sintetica delle Onde Cerebrali:
1. **Onde Alfa (α - Area Blu):** Fondamentali per il focus rilassato. L'autofagia neurale pulisce le sinapsi dalle scorie metaboliche ripristinando la sincronia ottimale (onde Alfa elevate). Se il flusso cala, le Alfa crollano.
2. **Onde Beta (β - Area Rossa):** Associate a forte stress cognitivo e iperattività. Un'adeguata autofagia agisce da scudo protettivo contro l'eccitotossicità sinaptica dovuta al sovraccarico cognitivo.
3. **Onde Theta (θ - Area Verde):** Rappresentano lo stato di sonno profondo o di meditazione riparativa. Quando l'affaticamento e l'autofagia cooperano (per es. durante il sonno non-REM), la potenza Theta sale per agevolare il ripristino sinaptico.
""")

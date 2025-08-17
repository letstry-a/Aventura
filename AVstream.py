"""
Aventura 37 - Wirtschaftlichkeitsrechner
Streamlit Version mit Wiederverkaufswert & IRR

Starten mit: streamlit run aventura37_app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import math

# ===== Configuration & Constants =====
VALIDATION_RULES = {
    'price': {'min': 50000, 'max': 1000000, 'name': 'Kaufpreis', 'unit': '€'},
    'down': {'min': 0, 'max': 100, 'name': 'Eigenkapital', 'unit': '%'},
    'rate': {'min': 0, 'max': 15, 'name': 'Zinssatz', 'unit': '%'},
    'term': {'min': 1, 'max': 30, 'name': 'Laufzeit', 'unit': 'Jahre'},
    'week': {'min': 500, 'max': 15000, 'name': 'Charterpreis', 'unit': '€'},
    'weeks': {'min': 1, 'max': 52, 'name': 'Wochen', 'unit': 'Wo'},
    'mgmt': {'min': 0, 'max': 50, 'name': 'Management', 'unit': '%'},
    'fixed': {'min': 0, 'max': 100000, 'name': 'Fixkosten', 'unit': '€'},
    'reserves': {'min': 0, 'max': 50000, 'name': 'Rücklagen', 'unit': '€'},
    'horizon': {'min': 1, 'max': 30, 'name': 'Horizont', 'unit': 'Jahre'},
    'resale': {'min': 0, 'max': 120, 'name': 'Wiederverkauf', 'unit': '%'}
}

# ===== Utility Functions =====
def format_eur(value: float) -> str:
    """Format currency with proper scaling"""
    if not np.isfinite(value):
        return "—"
    
    if abs(value) >= 1e9:
        return f"{value/1e9:.1f} Mrd €"
    elif abs(value) >= 1e6:
        return f"{value/1e6:.1f} Mio €"
    else:
        return f"{value:,.0f} €".replace(',', '.')

def format_percent(value: float, decimals: int = 1) -> str:
    """Format percentage"""
    if not np.isfinite(value):
        return "—"
    return f"{value:.{decimals}f}%"

def clamp(value: float, min_val: float, max_val: float) -> float:
    """Clamp value between min and max"""
    return max(min_val, min(max_val, value))

# ===== Validation Functions =====
def validate_input(key: str, value: float) -> Tuple[bool, str]:
    """Validate input value against rules"""
    rule = VALIDATION_RULES.get(key)
    if not rule:
        return True, ""
    
    if not np.isfinite(value):
        return False, f"{rule['name']} muss eine gültige Zahl sein"
    
    if value < rule['min'] or value > rule['max']:
        return False, f"{rule['name']} muss zwischen {rule['min']} und {rule['max']} {rule['unit']} liegen"
    
    # Business logic validation
    if key == 'weeks' and value > 30:
        return False, "Mehr als 30 Wochen Charter/Jahr ist unrealistisch"
    
    return True, ""

# ===== Financial Calculation Functions =====
def calculate_annuity(principal: float, rate_percent: float, years: int) -> float:
    """Calculate annuity payment"""
    if not all(np.isfinite([principal, rate_percent, years])):
        raise ValueError("Ungültige Parameter für Annuitätsberechnung")
    
    if years <= 0 or principal <= 0:
        return 0.0
    
    rate = rate_percent / 100
    if rate == 0:
        return principal / years
    
    annuity = principal * (rate / (1 - (1 + rate) ** -years))
    
    if not np.isfinite(annuity):
        raise ValueError("Annuitätsberechnung ergab ungültiges Ergebnis")
    
    return annuity

def calculate_loan_details(price: float, down_percent: float, rate: float, term: int) -> Dict[str, float]:
    """Calculate loan details"""
    down_payment = price * (down_percent / 100)
    loan_amount = price - down_payment
    annuity = calculate_annuity(loan_amount, rate, term) if loan_amount > 0 else 0
    
    return {
        'down_payment': down_payment,
        'loan_amount': loan_amount,
        'annuity': annuity
    }

def calculate_operational_costs(revenue: float, mgmt_percent: float, fixed_costs: float, reserves: float) -> Dict[str, float]:
    """Calculate operational costs"""
    mgmt_cost = revenue * (mgmt_percent / 100)
    total_op_costs = fixed_costs + reserves
    
    return {
        'mgmt_cost': mgmt_cost,
        'total_op_costs': total_op_costs
    }

def calculate_npv(rate: float, cashflows: List[float]) -> float:
    """Calculate Net Present Value"""
    if not cashflows:
        return np.nan
    
    npv = 0.0
    for i, cf in enumerate(cashflows):
        if not np.isfinite(cf):
            return np.nan
        npv += cf / (1 + rate) ** i
    
    return npv

def compute_irr(cashflows: List[float]) -> float:
    """Compute Internal Rate of Return using bisection method"""
    try:
        if len(cashflows) < 2:
            return np.nan
        
        # Check for valid cashflow pattern
        has_positive = any(cf > 0 for cf in cashflows if np.isfinite(cf))
        has_negative = any(cf < 0 for cf in cashflows if np.isfinite(cf))
        
        if not (has_positive and has_negative):
            return np.nan
        
        # Bisection method
        lower_bound = -0.99
        upper_bound = 2.0
        
        # Try to find reasonable bounds
        for _ in range(20):
            npv_lower = calculate_npv(lower_bound, cashflows)
            npv_upper = calculate_npv(upper_bound, cashflows)
            
            if not (np.isfinite(npv_lower) and np.isfinite(npv_upper)):
                break
            
            if npv_lower * npv_upper <= 0:
                break
            
            upper_bound += 1.0
        
        # Bisection iterations
        for _ in range(100):
            mid_point = (lower_bound + upper_bound) / 2
            npv_mid = calculate_npv(mid_point, cashflows)
            
            if not np.isfinite(npv_mid):
                break
            
            if abs(npv_mid) < 1e-10:
                return mid_point
            
            npv_lower = calculate_npv(lower_bound, cashflows)
            if npv_lower * npv_mid <= 0:
                upper_bound = mid_point
            else:
                lower_bound = mid_point
            
            if abs(upper_bound - lower_bound) < 1e-10:
                break
        
        result = (lower_bound + upper_bound) / 2
        return result if np.isfinite(result) else np.nan
        
    except Exception as e:
        st.error(f"Fehler in IRR-Berechnung: {e}")
        return np.nan

def build_financial_schedule(inputs: Dict[str, float]) -> Dict:
    """Build complete financial schedule"""
    try:
        # Calculate basic values
        revenue = inputs['week'] * inputs['weeks']
        loan_details = calculate_loan_details(inputs['price'], inputs['down'], inputs['rate'], inputs['term'])
        op_costs = calculate_operational_costs(revenue, inputs['mgmt'], inputs['fixed'], inputs['reserves'])
        resale_value = inputs['price'] * (inputs['resale'] / 100)
        
        # Initialize tracking variables
        remaining_debt = loan_details['loan_amount']
        cumulative_cf = -loan_details['down_payment']
        cashflows = [-loan_details['down_payment']]  # Initial equity
        rows = []
        
        # Generate yearly schedule
        for year in range(1, int(inputs['horizon']) + 1):
            is_last_year = year == inputs['horizon']
            
            # Calculate loan payments
            interest = 0.0
            principal = 0.0
            payment = 0.0
            
            if remaining_debt > 0 and year <= inputs['term']:
                interest = remaining_debt * (inputs['rate'] / 100)
                principal = min(loan_details['annuity'] - interest, remaining_debt)
                payment = interest + principal
                remaining_debt = max(0, remaining_debt - principal)
            
            # Calculate cash flows
            sale_proceeds = resale_value if is_last_year else 0
            yearly_cashflow = revenue - op_costs['mgmt_cost'] - op_costs['total_op_costs'] - payment + sale_proceeds
            cumulative_cf += yearly_cashflow
            cashflows.append(yearly_cashflow)
            
            # Store row data
            rows.append({
                'year': year,
                'revenue': revenue,
                'mgmt_cost': op_costs['mgmt_cost'],
                'total_op_costs': op_costs['total_op_costs'],
                'interest': interest,
                'principal': principal,
                'payment': payment,
                'sale_proceeds': sale_proceeds,
                'cashflow': yearly_cashflow,
                'cumulative_cf': cumulative_cf,
                'remaining_debt': remaining_debt
            })
        
        return {
            **loan_details,
            'revenue': revenue,
            'mgmt_cost': op_costs['mgmt_cost'],
            'total_op_costs': op_costs['total_op_costs'],
            'resale_value': resale_value,
            'rows': rows,
            'cashflows': cashflows
        }
        
    except Exception as e:
        st.error(f"Fehler in der Finanzberechnung: {e}")
        raise

# ===== Streamlit App Functions =====
def create_chart(schedule_data: Dict) -> go.Figure:
    """Create interactive chart with Plotly"""
    rows = schedule_data['rows']
    
    years = [f"J{row['year']}" for row in rows]
    cashflows = [row['cashflow'] for row in rows]
    cumulative = [row['cumulative_cf'] for row in rows]
    
    # Create subplots with secondary y-axis
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    
    # Add cashflow bars
    fig.add_trace(
        go.Bar(
            x=years,
            y=cashflows,
            name="Jahres-Cashflow",
            marker_color=['#22c55e' if cf >= 0 else '#ef4444' for cf in cashflows],
            yaxis='y',
            opacity=0.8
        ),
        secondary_y=False
    )
    
    # Add cumulative line
    fig.add_trace(
        go.Scatter(
            x=years,
            y=cumulative,
            mode='lines+markers',
            name="Kumulierter Cashflow",
            line=dict(color='#38bdf8', width=3),
            yaxis='y2'
        ),
        secondary_y=True
    )
    
    # Update layout
    fig.update_layout(
        title="Cashflow-Entwicklung über den Planungszeitraum",
        xaxis_title="Jahr",
        height=500,
        showlegend=True,
        hovermode='x unified'
    )
    
    fig.update_yaxes(title_text="Jahres-Cashflow (€)", secondary_y=False)
    fig.update_yaxes(title_text="Kumulierter Cashflow (€)", secondary_y=True)
    
    return fig

def create_schedule_table(schedule_data: Dict) -> pd.DataFrame:
    """Create schedule table as DataFrame"""
    rows = schedule_data['rows']
    
    df = pd.DataFrame([
        {
            'Jahr': f"J{row['year']}",
            'Umsatz': format_eur(row['revenue']),
            'Management': format_eur(row['mgmt_cost']),
            'Fix+Rückl.': format_eur(row['total_op_costs']),
            'Zinsen': format_eur(row['interest']),
            'Tilgung': format_eur(row['principal']),
            'Rate': format_eur(row['payment']),
            'Verkauf': format_eur(row['sale_proceeds']) if row['sale_proceeds'] > 0 else '—',
            'Cashflow': f"{'+ ' if row['cashflow'] >= 0 else ''}{format_eur(row['cashflow'])}",
            'Kumuliert': f"{'+ ' if row['cumulative_cf'] >= 0 else ''}{format_eur(row['cumulative_cf'])}",
            'Restschuld': format_eur(row['remaining_debt'])
        }
        for row in rows
    ])
    
    return df

def save_configuration(inputs: Dict[str, float]) -> bytes:
    """Save configuration as JSON"""
    config = {
        'version': '2.0',
        'timestamp': datetime.now().isoformat(),
        'inputs': inputs
    }
    return json.dumps(config, indent=2).encode('utf-8')

def load_configuration(uploaded_file) -> Optional[Dict[str, float]]:
    """Load configuration from uploaded JSON file"""
    try:
        config = json.loads(uploaded_file.getvalue().decode('utf-8'))
        
        if 'inputs' not in config:
            st.error("Ungültiges Konfigurationsformat")
            return None
        
        # Validate loaded values
        validated_inputs = {}
        for key, value in config['inputs'].items():
            if key in VALIDATION_RULES:
                is_valid, error_msg = validate_input(key, value)
                if is_valid:
                    validated_inputs[key] = value
                else:
                    st.warning(f"Überspringe ungültigen Wert für {key}: {error_msg}")
        
        if not validated_inputs:
            st.error("Keine gültigen Werte in der Datei gefunden")
            return None
        
        st.success(f"Konfiguration geladen ({len(validated_inputs)} Werte)")
        return validated_inputs
        
    except Exception as e:
        st.error(f"Fehler beim Laden der Konfiguration: {e}")
        return None

def run_self_tests() -> List[Dict]:
    """Run self-tests and return results"""
    tests = []
    
    try:
        # Test 1: Annuity calculation
        ann1 = calculate_annuity(100000, 0, 10)
        tests.append({
            'name': 'Annuität 0%/10J = 10.000',
            'pass': abs(ann1 - 10000) < 0.01,
            'value': f"{ann1:.2f}"
        })
        
        # Test 2: Annuity with interest
        ann2 = calculate_annuity(300000, 3.5, 10)
        tests.append({
            'name': 'Annuität 300k/3,5%/10J ≈ 35.649',
            'pass': abs(ann2 - 35649) < 50,
            'value': f"{ann2:.2f}"
        })
        
        # Test 3: Schedule generation
        test_inputs = {
            'price': 300000, 'down': 0, 'rate': 3.5, 'term': 10,
            'week': 4000, 'weeks': 16, 'mgmt': 25, 'fixed': 15000, 
            'reserves': 5000, 'horizon': 10, 'resale': 50
        }
        schedule = build_financial_schedule(test_inputs)
        tests.append({
            'name': 'Schedule Länge = 10',
            'pass': len(schedule['rows']) == 10,
            'value': str(len(schedule['rows']))
        })
        
        # Test 4: IRR calculation
        irr = compute_irr(schedule['cashflows'])
        tests.append({
            'name': 'IRR ist valide Zahl',
            'pass': np.isfinite(irr),
            'value': f"{irr*100:.2f}%" if np.isfinite(irr) else 'NaN'
        })
        
        # Test 5: Input validation
        is_valid, _ = validate_input('price', 300000)
        tests.append({
            'name': 'Eingabevalidierung funktioniert',
            'pass': is_valid,
            'value': 'OK' if is_valid else 'Fehler'
        })
        
    except Exception as e:
        tests.append({
            'name': 'Selbsttest Ausführung',
            'pass': False,
            'value': str(e)
        })
    
    return tests

# ===== Main Streamlit App =====
def main():
    st.set_page_config(
        page_title="Aventura 37 - Wirtschaftlichkeitsrechner",
        page_icon="⛵",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    st.title("⛵ Aventura 37 - Wirtschaftlichkeitsrechner")
    st.subheader("Mit Wiederverkaufswert & jährlicher Rendite (IRR) - Streamlit Version")
    
    # Initialize session state
    if 'inputs' not in st.session_state:
        st.session_state.inputs = {
            'price': 300000,
            'down': 0,
            'rate': 3.5,
            'term': 10,
            'week': 4000,
            'weeks': 16,
            'mgmt': 25,
            'fixed': 15000,
            'reserves': 5000,
            'horizon': 10,
            'resale': 50
        }
    
    # Sidebar for inputs
    with st.sidebar:
        st.header("📊 Eingaben")
        
        # Load/Save configuration
        st.subheader("Konfiguration")
        uploaded_file = st.file_uploader("Konfiguration laden", type=['json'])
        if uploaded_file is not None:
            loaded_inputs = load_configuration(uploaded_file)
            if loaded_inputs:
                st.session_state.inputs.update(loaded_inputs)
                st.rerun()
        
        config_data = save_configuration(st.session_state.inputs)
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
        st.download_button(
            label="Konfiguration speichern",
            data=config_data,
            file_name=f"aventura37-kalkulation-{timestamp}.json",
            mime="application/json"
        )
        
        st.divider()
        
        # Input controls
        st.subheader("Boot & Finanzierung")
        st.session_state.inputs['price'] = st.number_input(
            "Kaufpreis Boot (€)",
            min_value=50000, max_value=1000000, step=5000,
            value=st.session_state.inputs['price'],
            format="%d"
        )
        
        st.session_state.inputs['down'] = st.slider(
            "Eigenkapital-Anteil (%)",
            min_value=0, max_value=100, step=1,
            value=st.session_state.inputs['down']
        )
        
        st.session_state.inputs['rate'] = st.number_input(
            "Zinssatz p.a. (%)",
            min_value=0.0, max_value=15.0, step=0.1,
            value=st.session_state.inputs['rate'],
            format="%.1f"
        )
        
        st.session_state.inputs['term'] = st.slider(
            "Darlehenslaufzeit (Jahre)",
            min_value=1, max_value=30, step=1,
            value=st.session_state.inputs['term']
        )
        
        st.subheader("Charter-Betrieb")
        st.session_state.inputs['week'] = st.number_input(
            "Charterpreis / Woche (€ netto)",
            min_value=500, max_value=15000, step=100,
            value=st.session_state.inputs['week'],
            format="%d"
        )
        
        st.session_state.inputs['weeks'] = st.slider(
            "Vercharterte Wochen / Jahr",
            min_value=1, max_value=52, step=1,
            value=st.session_state.inputs['weeks']
        )
        
        st.session_state.inputs['mgmt'] = st.slider(
            "Managementgebühr (% vom Umsatz)",
            min_value=0, max_value=50, step=1,
            value=st.session_state.inputs['mgmt']
        )
        
        st.subheader("Kosten & Planung")
        st.session_state.inputs['fixed'] = st.number_input(
            "Fixkosten p.a. (€)",
            min_value=0, max_value=100000, step=500,
            value=st.session_state.inputs['fixed'],
            format="%d"
        )
        
        st.session_state.inputs['reserves'] = st.number_input(
            "Rücklagen p.a. (€)",
            min_value=0, max_value=50000, step=500,
            value=st.session_state.inputs['reserves'],
            format="%d"
        )
        
        st.session_state.inputs['horizon'] = st.slider(
            "Planungshorizont (Jahre)",
            min_value=1, max_value=30, step=1,
            value=st.session_state.inputs['horizon']
        )
        
        st.session_state.inputs['resale'] = st.slider(
            "Wiederverkaufswert (% vom Kaufpreis)",
            min_value=0, max_value=120, step=1,
            value=st.session_state.inputs['resale']
        )
        
        # Validation status
        validation_errors = []
        for key, value in st.session_state.inputs.items():
            is_valid, error_msg = validate_input(key, value)
            if not is_valid:
                validation_errors.append(error_msg)
        
        if validation_errors:
            st.error("Eingabefehler:")
            for error in validation_errors:
                st.error(f"• {error}")
        else:
            st.success("✅ Alle Eingaben sind gültig")
    
    # Main content area
    if not validation_errors:
        try:
            # Calculate financial schedule
            schedule_data = build_financial_schedule(st.session_state.inputs)
            irr = compute_irr(schedule_data['cashflows'])
            
            # KPI Cards
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric(
                    "Jahresumsatz",
                    format_eur(schedule_data['revenue'])
                )
            
            with col2:
                st.metric(
                    "Annuität p.a.",
                    format_eur(schedule_data['annuity']) if schedule_data['annuity'] > 0 else "—"
                )
            
            with col3:
                st.metric(
                    "Wiederverkaufserlös",
                    format_eur(schedule_data['resale_value'])
                )
            
            with col4:
                irr_text = format_percent(irr * 100, 2) if np.isfinite(irr) else "—"
                irr_delta = None
                if np.isfinite(irr):
                    if irr >= 0.05:  # 5%
                        irr_delta = "Gut"
                    elif irr >= 0:
                        irr_delta = "OK"
                    else:
                        irr_delta = "Negativ"
                
                st.metric(
                    "Jährliche Rendite (IRR)",
                    irr_text,
                    delta=irr_delta
                )
            
            # Second row of KPIs
            col5, col6, col7, col8 = st.columns(4)
            
            with col5:
                cf1 = schedule_data['rows'][0]['cashflow']
                cf1_delta = "Positiv" if cf1 >= 0 else "Negativ"
                st.metric(
                    "Cashflow Jahr 1",
                    format_eur(cf1),
                    delta=cf1_delta
                )
            
            with col6:
                break_even_row = next((row for row in schedule_data['rows'] if row['cumulative_cf'] >= 0), None)
                break_even_text = f"J{break_even_row['year']}" if break_even_row else "—"
                st.metric(
                    "Break-even Jahr",
                    break_even_text
                )
            
            with col7:
                total_investment = schedule_data['down_payment']
                st.metric(
                    "Eigenkapital",
                    format_eur(total_investment)
                )
            
            with col8:
                total_return = schedule_data['rows'][-1]['cumulative_cf']
                return_delta = "Gewinn" if total_return >= 0 else "Verlust"
                st.metric(
                    "Gesamtrendite",
                    format_eur(total_return),
                    delta=return_delta
                )
            
            st.divider()
            
            # Chart
            st.subheader("📈 Cashflow-Entwicklung")
            fig = create_chart(schedule_data)
            st.plotly_chart(fig, use_container_width=True)
            
            st.info("**Balken:** Jahres-Cashflow · **Linie:** Kumulierter Cashflow inkl. Eigenkapital. IRR basiert auf Eigenkapital (CF0), Jahres-CFs & Wiederverkauf (Ende Horizont).")
            
            # Schedule Table
            st.subheader("📋 Amortisations-/Tilgungsplan")
            df = create_schedule_table(schedule_data)
            st.dataframe(df, use_container_width=True, hide_index=True)
            
            # Self-tests (in expander)
            with st.expander("🔧 Diagnose & Selbsttests"):
                tests = run_self_tests()
                for test in tests:
                    status = "✅ PASS" if test['pass'] else "❌ FAIL"
                    st.write(f"{status} — {test['name']} *(Wert: {test['value']})*")
            
            # Footer
            st.divider()
            st.caption("📋 Planungstool – keine steuerliche/rechtliche Beratung. Alle Werte netto. Kredit als Annuität.")
            
        except Exception as e:
            st.error(f"Berechnungsfehler: {e}")
            st.exception(e)
    else:
        st.warning("Bitte korrigieren Sie die Eingabefehler in der Seitenleiste.")

if __name__ == "__main__":
    main()
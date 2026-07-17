from http.server import BaseHTTPRequestHandler
import io
import time
import datetime
import json
import os
import pandas as pd
import numpy as np
from neo_api_client import NeoAPI

class KotakNeoServerlessCore:
    def __init__(self, consumer_key: str, mobile_number: str, ucc: str, totp: str, mpin: str, strike_interval=50):
        self.client = NeoAPI(environment='prod', consumer_key=consumer_key)
        self.mobile_number = mobile_number
        self.ucc = ucc
        self.totp = totp
        self.mpin = mpin
        self.strike_interval = strike_interval
        self.scrip_master_df = None

    def authenticate_session(self):
        """Validates credentials against Kotak Trade API gateway."""
        try:
            self.client.totp_login(mobile_number=self.mobile_number, ucc=self.ucc, totp=self.totp)
            self.client.totp_validate(mpin=self.mpin)
        except Exception as e:
            raise ConnectionError(f"Kotak Auth Failed: {str(e)}")

    def load_scrip_master(self):
        """Downloads the active scrip master directly to Vercel's ephemeral disk layout."""
        # Serverless systems only allow file writes inside the specialized /tmp/ workspace zone
        tmp_path = "/tmp/nse_fo.csv"
        
        if os.path.exists(tmp_path):
            self.scrip_master_df = pd.read_csv(tmp_path)
        else:
            file_path = self.client.scrip_master(exchange_segment="nse_fo")
            self.scrip_master_df = pd.read_csv(file_path)
            self.scrip_master_df.to_csv(tmp_path, index=False)
            
        if self.scrip_master_df.empty:
            raise ValueError("Broker instrument table loaded empty.")

    def locate_target_options(self, atm_strike: int) -> dict:
        """Filters out specific option contract token sets."""
        df = self.scrip_master_df.copy()
        df['pStrikePrice'] = pd.to_numeric(df['pStrikePrice'], errors='coerce')
        nifty_opts = df[df['psymbolname'].str.upper() == 'NIFTY'].copy()
        
        target_strikes = [atm_strike - self.strike_interval, atm_strike, atm_strike + self.strike_interval]
        strike_matrix = nifty_opts[nifty_opts['pStrikePrice'].isin(target_strikes)].copy()
        
        strike_matrix['expiry_dt'] = pd.to_datetime(strike_matrix['pexpirydate'], errors='coerce')
        today = pd.Timestamp(datetime.date.today())
        future_opts = strike_matrix[strike_matrix['expiry_dt'] >= today]
        
        if future_opts.empty:
            target_expiry = strike_matrix.sort_values(by='expiry_dt', ascending=False)['pexpirydate'].iloc[0]
        else:
            target_expiry = future_opts.sort_values(by='expiry_dt')['pexpirydate'].iloc[0]
            
        weekly_matrix = strike_matrix[strike_matrix['pexpirydate'] == target_expiry]
        
        scrip_map = {}
        for strike in target_strikes:
            strike_rows = weekly_matrix[weekly_matrix['pStrikePrice'] == strike]
            ce_slice = strike_rows[strike_rows['pOptionType'].str.upper() == 'CE']
            pe_slice = strike_rows[strike_rows['pOptionType'].str.upper() == 'PE']
            
            scrip_map[strike] = {
                "CE_token": str(ce_slice['pSymbol'].iloc[0]),
                "PE_token": str(pe_slice['pSymbol'].iloc[0]),
                "CE_symbol": str(ce_slice['pTrdSymbol'].iloc[0]),
                "PE_symbol": str(pe_slice['pTrdSymbol'].iloc[0])
            }
        return {"map": scrip_map, "expiry": target_expiry}

    def get_snapshots_batch(self, scrip_map: dict) -> dict:
        """Queries client.quotes bulk API to extract live prices, volume, and open interest."""
        instruments_list = []
        for strike, tokens in scrip_map.items():
            instruments_list.append({"instrument_token": tokens["CE_token"], "exchange_segment": "nse_fo"})
            instruments_list.append({"instrument_token": tokens["PE_token"], "exchange_segment": "nse_fo"})
            
        raw_response = self.client.quotes(instrument_tokens=instruments_list, quote_type="all")
        processed_data = {}
        for item in raw_response:
            token = str(item.get('instrument_token'))
            processed_data[token] = {
                "live_price": float(item.get('last_traded_price', 0) or 0),
                "volume": int(item.get('volume', item.get('vlm', 0)) or 0),
                "oi": int(item.get('open_interest', item.get('oi', 0)) or 0)
            }
        return processed_data

    def run_calculation_matrix(self, spot: float, high: float, low: float, sampling_seconds=30) -> dict:
        """Executes the quantitative matrix stack and packages outputs into a response block."""
        atm_strike = round(spot / 50) * 50
        meta = self.locate_target_options(atm_strike)
        scrip_map = meta["map"]
        
        # CPR Calculations
        pivot = (high + low + spot) / 3.0
        bc = (high + low) / 2.0
        tc = (2.0 * pivot) - bc
        
        # Timestep T1
        data_t1 = self.get_snapshots_batch(scrip_map)
        
        # Sampling Interval Delay
        time.sleep(sampling_seconds)
        
        # Timestep T2
        data_t2 = self.get_snapshots_batch(scrip_map)
        
        # Velocity Math Execution Loop
        delta_put_vol, delta_call_vol, total_delta_vol = 0, 0, 0
        delta_put_oi, delta_call_oi = 0, 0
        
        for strike, tokens in scrip_map.items():
            c_tok, p_tok = tokens["CE_token"], tokens["PE_token"]
            c_vol_delta = data_t2[c_tok]["volume"] - data_t1[c_tok]["volume"]
            p_vol_delta = data_t2[p_tok]["volume"] - data_t1[p_tok]["volume"]
            
            delta_call_vol += c_vol_delta
            delta_put_vol += p_vol_delta
            total_delta_vol += (c_vol_delta + p_vol_delta)
            
            delta_call_oi += (data_t2[c_tok]["oi"] - data_t1[c_tok]["oi"])
            delta_put_oi += (data_t2[p_tok]["oi"] - data_t1[p_tok]["oi"])

        mu_v = ((delta_put_vol - delta_call_vol) / total_delta_vol * 100) if total_delta_vol > 0 else 0.0
        mu_oi = ((delta_put_oi - delta_call_oi) / total_delta_vol * 10000) if total_delta_vol > 0 else 0.0
        
        ce_token = scrip_map[atm_strike]["CE_token"]
        pe_token = scrip_map[atm_strike]["PE_token"]
        d_ce_dt = (data_t2[ce_token]["live_price"] - data_t1[ce_token]["live_price"]) / sampling_seconds
        d_pe_dt = (data_t2[pe_token]["live_price"] - data_t1[pe_token]["live_price"]) / sampling_seconds
        pi_v = (d_ce_dt - d_pe_dt) * 100
        
        # Build Strategic Strategy Matrix Flags
        vol_sig = "BULLISH" if mu_v > 5.0 else ("BEARISH" if mu_v < -5.0 else "NEUTRAL")
        oi_sig = "BULLISH" if mu_oi > 1.5 else ("BEARISH" if mu_oi < -1.5 else "NEUTRAL")
        skew_sig = "BULLISH" if pi_v > 0.2 else ("BEARISH" if pi_v < -0.2 else "NEUTRAL")
        
        if vol_sig == "BULLISH" and oi_sig == "BULLISH" and skew_sig == "BULLISH" and spot > max(tc, bc):
            action = "BUY BULL CALL SPREAD"
        elif vol_sig == "BEARISH" and oi_sig == "BEARISH" and skew_sig == "BEARISH" and spot < min(tc, bc):
            action = "BUY BEAR PUT SPREAD"
        else:
            action = "STAY IN CASH"

        return {
            "timestamp": datetime.datetime.now().isoformat(),
            "spot_price": spot,
            "cpr": {"tc": round(max(tc, bc), 2), "pivot": round(pivot, 2), "bc": round(min(tc, bc), 2)},
            "indicators": {"volume_momentum_pct": round(mu_v, 3), "oi_momentum": round(mu_oi, 3), "premium_skew": round(pi_v, 3)},
            "signals": {"volume": vol_sig, "oi": oi_sig, "skew": skew_sig},
            "recommended_action": action
        }

class handler(BaseHTTPRequestHandler):
    """The formal native HTTP web entry point Vercel's wrapper looks for."""
    def do_POST(self):
        content_length = int(self.headers['Content-Length'])
        post_data = self.rfile.read(content_length)
        payload = json.loads(post_data.decode('utf-8'))
        
        try:
            # Route inputs from incoming JSON data dictionary requests
            engine = KotakNeoServerlessCore(
                consumer_key=payload["consumer_key"],
                mobile_number=payload["mobile_number"],
                ucc=payload["ucc"],
                totp=payload["totp"],
                mpin=payload["mpin"]
            )
            engine.authenticate_session()
            engine.load_scrip_master()
            
            output_report = engine.run_calculation_matrix(
                spot=float(payload["current_spot"]),
                high=float(payload["day_high"]),
                low=float(payload["day_low"]),
                sampling_seconds=30
            )
            
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(output_report).encode('utf-8'))
            
        except Exception as error:
            self.send_response(500)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps({"status": "HALTED", "error": str(error)}).encode('utf-8'))
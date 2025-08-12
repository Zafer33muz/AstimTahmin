# -*- coding: utf-8 -*-
"""
Gelişmiş Astım Riski Tahmin Sistemi
Created on Tue Aug 12 10:01:03 2025
@author: Zafer - Geliştirilmiş Versiyon (İsim/Soyisim ve Örnek Veri Eklentileri)
"""

import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import os

class ModernAstimRiskiTahminSistemi:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = [
            'yas', 'cinsiyet', 'sigara_kullanimi', 'aile_gecmisi', 
            'allerji_gecmisi', 'hava_kirliligi', 'egzersiz_siklik',
            'stres_seviyesi', 'beslenme_kalitesi', 'bmi'
        ]
        
        self.external_data = None
        self.model_trained = False
        self.saved_records = []  # Kaydedilen hasta kayıtları

        # Durum göstergesi değişkeni
        self.root = tk.Tk()  # Tkinter ana pencere
        self.status_var = tk.StringVar()
        self.status_var.set("Hazır")  # başlangıç mesajı

        # Temalar ve stiller
        self.setup_styles()
        
        # Başlangıç verisi oluştur ve modeli eğit
        self.veri_olustur()
        self.modeli_egit()
        
        # GUI'yi başlat
        self.gui_olustur()
        
    
    def setup_styles(self):
        """Modern tema ve stil ayarları"""
        self.colors = {
            'primary': '#2c3e50',
            'secondary': '#3498db',
            'success': '#27ae60',
            'warning': '#f39c12',
            'danger': '#e74c3c',
            'light': '#ecf0f1',
            'dark': '#34495e',
            'white': '#ffffff',
            'background': '#f8f9fa'
        }
        
        self.fonts = {
            'title': ('Segoe UI', 24, 'bold'),
            'subtitle': ('Segoe UI', 14, 'bold'),
            'normal': ('Segoe UI', 10),
            'small': ('Segoe UI', 8),
            'button': ('Segoe UI', 10, 'bold')
        }
    
    def veri_olustur(self):
        """Örnek astım riski veri seti oluşturur"""
        np.random.seed(42)
        n_samples = 1000
        
        # Özellikler
        yas = np.random.normal(35, 15, n_samples).astype(int)
        yas = np.clip(yas, 5, 80)
        
        cinsiyet = np.random.choice(['Erkek', 'Kadın'], n_samples)
        sigara = np.random.choice(['Hiç', 'Eski', 'Güncel'], n_samples, p=[0.6, 0.25, 0.15])
        aile_gecmisi = np.random.choice(['Var', 'Yok'], n_samples, p=[0.3, 0.7])
        allerji = np.random.choice(['Var', 'Yok'], n_samples, p=[0.4, 0.6])
        hava_kirliligi = np.random.choice(['Düşük', 'Orta', 'Yüksek'], n_samples, p=[0.3, 0.5, 0.2])
        egzersiz = np.random.choice(['Hiç', 'Az', 'Orta', 'Çok'], n_samples, p=[0.2, 0.3, 0.35, 0.15])
        stres = np.random.randint(1, 11, n_samples)
        beslenme = np.random.randint(1, 11, n_samples)
        bmi = np.random.normal(25, 5, n_samples)
        bmi = np.clip(bmi, 15, 45)
        
        # Astım riski hesapla
        risk_score = np.zeros(n_samples)
        
        risk_score += np.where(yas < 18, 2, 0)
        risk_score += np.where(yas > 65, 1, 0)
        risk_score += np.where(sigara == 'Güncel', 3, 0)
        risk_score += np.where(sigara == 'Eski', 1, 0)
        risk_score += np.where(aile_gecmisi == 'Var', 2, 0)
        risk_score += np.where(allerji == 'Var', 2, 0)
        risk_score += np.where(hava_kirliligi == 'Yüksek', 2, 0)
        risk_score += np.where(hava_kirliligi == 'Orta', 1, 0)
        risk_score += np.where(egzersiz == 'Hiç', 2, 0)
        risk_score += np.where(egzersiz == 'Az', 1, 0)
        risk_score += np.where(stres > 7, 1, 0)
        risk_score += np.where(beslenme < 5, 1, 0)
        risk_score += np.where(bmi > 30, 1, 0)
        
        astim_riski = np.where(risk_score >= 6, 'Yüksek',
                              np.where(risk_score >= 3, 'Orta', 'Düşük'))
        
        self.data = pd.DataFrame({
            'yas': yas,
            'cinsiyet': cinsiyet,
            'sigara_kullanimi': sigara,
            'aile_gecmisi': aile_gecmisi,
            'allerji_gecmisi': allerji,
            'hava_kirliligi': hava_kirliligi,
            'egzersiz_siklik': egzersiz,
            'stres_seviyesi': stres,
            'beslenme_kalitesi': beslenme,
            'bmi': bmi,
            'astim_riski': astim_riski
        })
    
    def ornek_veri_ekle(self):
        """Form alanlarına örnek veri ekler"""
        ornek_veriler = [
            {
                'isim': 'Ahmet',
                'soyisim': 'Yılmaz',
                'yas': 45,
                'cinsiyet': 'Erkek',
                'sigara_kullanimi': 'Eski',
                'aile_gecmisi': 'Var',
                'allerji_gecmisi': 'Var',
                'hava_kirliligi': 'Yüksek',
                'egzersiz_siklik': 'Az',
                'stres_seviyesi': 7,
                'beslenme_kalitesi': 4,
                'bmi': 28.5
            },
            {
                'isim': 'Ayşe',
                'soyisim': 'Kaya',
                'yas': 32,
                'cinsiyet': 'Kadın',
                'sigara_kullanimi': 'Hiç',
                'aile_gecmisi': 'Yok',
                'allerji_gecmisi': 'Var',
                'hava_kirliligi': 'Orta',
                'egzersiz_siklik': 'Orta',
                'stres_seviyesi': 5,
                'beslenme_kalitesi': 7,
                'bmi': 23.2
            },
            {
                'isim': 'Mehmet',
                'soyisim': 'Demir',
                'yas': 28,
                'cinsiyet': 'Erkek',
                'sigara_kullanimi': 'Güncel',
                'aile_gecmisi': 'Var',
                'allerji_gecmisi': 'Var',
                'hava_kirliligi': 'Yüksek',
                'egzersiz_siklik': 'Hiç',
                'stres_seviyesi': 9,
                'beslenme_kalitesi': 3,
                'bmi': 32.1
            },
            {
                'isim': 'Fatma',
                'soyisim': 'Öz',
                'yas': 55,
                'cinsiyet': 'Kadın',
                'sigara_kullanimi': 'Hiç',
                'aile_gecmisi': 'Yok',
                'allerji_gecmisi': 'Yok',
                'hava_kirliligi': 'Düşük',
                'egzersiz_siklik': 'Çok',
                'stres_seviyesi': 3,
                'beslenme_kalitesi': 9,
                'bmi': 21.8
            }
        ]
        
        # Rastgele bir örnek seç
        import random
        ornek = random.choice(ornek_veriler)
        
        # Form alanlarını doldur
        for key, value in ornek.items():
            if key in self.girdiler:
                widget = self.girdiler[key]
                if hasattr(widget, 'set'):
                    widget.set(value)
                elif hasattr(widget, 'delete'):
                    widget.delete(0, tk.END)
                    widget.insert(0, str(value))
        
        self.status_var.set(f"✅ Örnek veri eklendi: {ornek['isim']} {ornek['soyisim']}")
        messagebox.showinfo("Örnek Veri", f"Örnek hasta verisi eklendi:\n{ornek['isim']} {ornek['soyisim']}")
    
    def csv_yukle(self):
        """CSV dosyası yükler"""
        try:
            file_path = filedialog.askopenfilename(
                title="CSV Dosyası Seçin",
                filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
            )
            
            if file_path:
                # CSV dosyasını oku
                df = pd.read_csv(file_path, encoding='utf-8')
                
                # Sütun isimlerini kontrol et (isim ve soyisim opsiyonel)
                required_columns = self.feature_names + ['astim_riski']
                missing_columns = [col for col in required_columns if col not in df.columns]
                
                if missing_columns:
                    messagebox.showwarning(
                        "Eksik Sütunlar", 
                        f"CSV dosyasında şu sütunlar eksik:\n{', '.join(missing_columns)}\n\n"
                        f"Gerekli sütunlar:\n{', '.join(required_columns)}"
                    )
                    return False
                
                # Veriyi kontrol et ve temizle
                df = self.veri_temizle(df)
                
                if df is not None and len(df) > 0:
                    self.external_data = df
                    self.data = df  # Yeni veriyi kullan
                    
                    # Modeli yeniden eğit
                    self.modeli_egit()
                    
                    # Başarı mesajı
                    self.status_var.set(f"✅ CSV yüklendi: {len(df)} kayıt")
                    messagebox.showinfo("Başarılı", f"CSV dosyası başarıyla yüklendi!\n{len(df)} kayıt içe aktarıldı.")
                    
                    # Veri önizlemesi göster
                    self.veri_onizleme_goster(df)
                    return True
                else:
                    messagebox.showerror("Hata", "CSV dosyası işlenirken hata oluştu!")
                    return False
                    
        except Exception as e:
            messagebox.showerror("Hata", f"CSV dosyası yüklenirken hata oluştu:\n{str(e)}")
            return False
    
    def veri_temizle(self, df):
        """Veriyi temizler ve doğrular"""
        try:
            # Eksik değerleri kontrol et
            if df.isnull().any().any():
                eksik_sayisi = df.isnull().sum().sum()
                response = messagebox.askyesno(
                    "Eksik Değerler", 
                    f"Veri setinde {eksik_sayisi} eksik değer bulundu.\n"
                    "Eksik değerleri otomatik olarak doldurulsun mu?"
                )
                if response:
                    # Sayısal sütunlar için ortalama ile doldur
                    numeric_columns = df.select_dtypes(include=[np.number]).columns
                    df[numeric_columns] = df[numeric_columns].fillna(df[numeric_columns].mean())
                    
                    # Kategorik sütunlar için mod ile doldur
                    categorical_columns = df.select_dtypes(include=['object']).columns
                    for col in categorical_columns:
                        df[col] = df[col].fillna(df[col].mode()[0] if len(df[col].mode()) > 0 else 'Bilinmiyor')
                else:
                    # Eksik değerli satırları kaldır
                    df = df.dropna()
            
            # Veri tiplerini kontrol et ve düzelt
            if 'yas' in df.columns:
                df['yas'] = pd.to_numeric(df['yas'], errors='coerce')
            if 'stres_seviyesi' in df.columns:
                df['stres_seviyesi'] = pd.to_numeric(df['stres_seviyesi'], errors='coerce')
            if 'beslenme_kalitesi' in df.columns:
                df['beslenme_kalitesi'] = pd.to_numeric(df['beslenme_kalitesi'], errors='coerce')
            if 'bmi' in df.columns:
                df['bmi'] = pd.to_numeric(df['bmi'], errors='coerce')
            
            # Geçersiz değerleri kaldır
            df = df.dropna()
            
            return df
            
        except Exception as e:
            messagebox.showerror("Veri Temizleme Hatası", f"Veri temizlenirken hata oluştu:\n{str(e)}")
            return None
    
    def veri_onizleme_goster(self, df):
        """Yüklenen verinin önizlemesini gösterir"""
        preview_window = tk.Toplevel(self.root)
        preview_window.title("Veri Önizlemesi")
        preview_window.geometry("800x600")
        preview_window.configure(bg=self.colors['background'])
        
        # Frame oluştur
        main_frame = ttk.Frame(preview_window)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Başlık
        title_label = tk.Label(main_frame, text="Yüklenen Veri Önizlemesi", 
                              font=self.fonts['subtitle'], 
                              bg=self.colors['background'], 
                              fg=self.colors['primary'])
        title_label.pack(pady=(0, 20))
        
        # Veri bilgileri
        info_frame = ttk.Frame(main_frame)
        info_frame.pack(fill=tk.X, pady=(0, 10))
        
        tk.Label(info_frame, text=f"Toplam Kayıt: {len(df)}", font=self.fonts['normal']).pack(side=tk.LEFT)
        tk.Label(info_frame, text=f"Toplam Sütun: {len(df.columns)}", font=self.fonts['normal']).pack(side=tk.LEFT, padx=(20, 0))
        
        # Treeview oluştur
        columns = list(df.columns)
        tree = ttk.Treeview(main_frame, columns=columns, show='headings', height=15)
        
        # Sütun başlıklarını ayarla
        for col in columns:
            tree.heading(col, text=col)
            tree.column(col, width=100)
        
        # Veri ekle (ilk 100 kayıt)
        for _, row in df.head(100).iterrows():
            tree.insert('', tk.END, values=list(row))
        
        # Scrollbar ekle
        scrollbar = ttk.Scrollbar(main_frame, orient=tk.VERTICAL, command=tree.yview)
        tree.configure(yscrollcommand=scrollbar.set)
        
        tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Kapatma butonu
        close_btn = tk.Button(main_frame, text="Kapat", command=preview_window.destroy,
                             bg=self.colors['secondary'], fg=self.colors['white'],
                             font=self.fonts['button'], pady=5)
        close_btn.pack(pady=20)
    
    def modeli_egit(self):
        """Makine öğrenmesi modelini eğitir"""
        try:
            df_encoded = self.data.copy()
            
            categorical_columns = ['cinsiyet', 'sigara_kullanimi', 'aile_gecmisi', 
                                 'allerji_gecmisi', 'hava_kirliligi', 'egzersiz_siklik']
            
            # Label encoder'ları temizle
            self.label_encoders = {}
            
            for col in categorical_columns:
                if col in df_encoded.columns:
                    le = LabelEncoder()
                    df_encoded[col] = le.fit_transform(df_encoded[col])
                    self.label_encoders[col] = le
            
            # Hedef değişken
            target_le = LabelEncoder()
            df_encoded['astim_riski'] = target_le.fit_transform(df_encoded['astim_riski'])
            self.label_encoders['astim_riski'] = target_le
            
            # Özellikler ve hedef
            available_features = [f for f in self.feature_names if f in df_encoded.columns]
            X = df_encoded[available_features]
            y = df_encoded['astim_riski']
            
            # Veriyi böl
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            
            # Scaler'ı yeniden eğit
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)
            
            # Model
            self.model = RandomForestClassifier(
                n_estimators=100, 
                random_state=42,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2
            )
            
            self.model.fit(X_train_scaled, y_train)
            
            # Test
            y_pred = self.model.predict(X_test_scaled)
            accuracy = accuracy_score(y_test, y_pred)
            
            self.model_trained = True
            self.model_accuracy = accuracy
            
            self.status_var.set(f"✅ Model eğitildi - Doğruluk: %{accuracy*100:.1f}")
            
            print(f"Model Doğruluğu: {accuracy:.3f}")
            
        except Exception as e:
            messagebox.showerror("Model Eğitimi Hatası", f"Model eğitilirken hata oluştu:\n{str(e)}")
            self.model_trained = False
    
    def tahmin_yap(self, girdi_verileri):
        """Yeni veri için astım riski tahmini yapar"""
        if not self.model_trained or self.model is None:
            return "Model eğitilmedi!"
        
        try:
            # İsim ve soyisimi çıkar (model için gerekli değil)
            model_verileri = {k: v for k, v in girdi_verileri.items() if k in self.feature_names}
            df_input = pd.DataFrame([model_verileri])
            
            categorical_columns = ['cinsiyet', 'sigara_kullanimi', 'aile_gecmisi', 
                                 'allerji_gecmisi', 'hava_kirliligi', 'egzersiz_siklik']
            
            for col in categorical_columns:
                if col in df_input.columns and col in self.label_encoders:
                    try:
                        df_input[col] = self.label_encoders[col].transform(df_input[col])
                    except ValueError:
                        # Bilinmeyen kategori için en yaygın kategoriyi kullan
                        most_common = self.label_encoders[col].classes_[0]
                        df_input[col] = self.label_encoders[col].transform([most_common])
            
            X_scaled = self.scaler.transform(df_input[self.feature_names])
            
            prediction = self.model.predict(X_scaled)[0]
            probabilities = self.model.predict_proba(X_scaled)[0]
            
            risk_level = self.label_encoders['astim_riski'].inverse_transform([prediction])[0]
            
            prob_dict = {}
            for i, prob in enumerate(probabilities):
                class_name = self.label_encoders['astim_riski'].inverse_transform([i])[0]
                prob_dict[class_name] = prob
            
            return risk_level, prob_dict
            
        except Exception as e:
            return f"Tahmin hatası: {str(e)}"
    
    def gui_olustur(self):
        """Modern grafik kullanıcı arayüzü oluşturur"""
        self.root = tk.Tk()
        self.root.title("Astım Riski Tahmin Sistemi - Gelişmiş Versiyon")
        self.root.geometry("1200x800")
        self.root.configure(bg=self.colors['background'])
        
        # Stil ayarları
        style = ttk.Style()
        style.theme_use('clam')
        
        # Ana container
        main_container = tk.Frame(self.root, bg=self.colors['background'])
        main_container.pack(fill=tk.BOTH, expand=True)
        
        # Header
        self.create_header(main_container)
        
        # Content area
        content_frame = tk.Frame(main_container, bg=self.colors['background'])
        content_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)
        
        # Sol panel - Girdi formu
        left_panel = tk.Frame(content_frame, bg=self.colors['white'], relief=tk.RAISED, bd=2)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        
        # Sağ panel - Sonuçlar
        right_panel = tk.Frame(content_frame, bg=self.colors['white'], relief=tk.RAISED, bd=2)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(10, 0))
        
        self.create_input_form(left_panel)
        self.create_results_panel(right_panel)
        
        # Footer
        self.create_footer(main_container)
    
    def create_header(self, parent):
        """Başlık alanını oluşturur"""
        header_frame = tk.Frame(parent, bg=self.colors['primary'], height=100)
        header_frame.pack(fill=tk.X)
        header_frame.pack_propagate(False)
        
        # Başlık
        title_label = tk.Label(header_frame, text="🫁 ASTIM RİSKİ TAHMİN SİSTEMİ", 
                              font=self.fonts['title'], 
                              bg=self.colors['primary'], 
                              fg=self.colors['white'])
        title_label.pack(expand=True)
        
        # Alt başlık
        subtitle_label = tk.Label(header_frame, text="Gelişmiş Makine Öğrenmesi ile Kişiselleştirilmiş Risk Analizi", 
                                 font=self.fonts['normal'], 
                                 bg=self.colors['primary'], 
                                 fg=self.colors['light'])
        subtitle_label.pack()
    
    def create_input_form(self, parent):
        """Girdi formunu oluşturur"""
        # Form başlığı
        form_header = tk.Frame(parent, bg=self.colors['secondary'], height=50)
        form_header.pack(fill=tk.X, padx=2, pady=2)
        form_header.pack_propagate(False)
        
        tk.Label(form_header, text="📊 Hasta Bilgileri", 
                font=self.fonts['subtitle'], 
                bg=self.colors['secondary'], 
                fg=self.colors['white']).pack(expand=True)
        
        # Scroll frame
        canvas = tk.Canvas(parent, bg=self.colors['white'])
        scrollbar = ttk.Scrollbar(parent, orient="vertical", command=canvas.yview)
        scrollable_frame = tk.Frame(canvas, bg=self.colors['white'])
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        form_frame = tk.Frame(scrollable_frame, bg=self.colors['white'])
        form_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        self.girdiler = {}
        
        # Form alanları (İsim ve Soyisim eklendi)
        fields = [
            ("📝 İsim", "isim", "entry", {"width": 20}),
            ("📝 Soyisim", "soyisim", "entry", {"width": 20}),
            ("👤 Yaş", "yas", "spinbox", {"from_": 1, "to": 100, "width": 20}),
            ("⚥ Cinsiyet", "cinsiyet", "combobox", {"values": ['Erkek', 'Kadın']}),
            ("🚭 Sigara Kullanımı", "sigara_kullanimi", "combobox", {"values": ['Hiç', 'Eski', 'Güncel']}),
            ("👨‍👩‍👧‍👦 Ailede Astım Geçmişi", "aile_gecmisi", "combobox", {"values": ['Var', 'Yok']}),
            ("🤧 Allerji Geçmişi", "allerji_gecmisi", "combobox", {"values": ['Var', 'Yok']}),
            ("🏭 Hava Kirliliği", "hava_kirliligi", "combobox", {"values": ['Düşük', 'Orta', 'Yüksek']}),
            ("🏃‍♂️ Egzersiz Sıklığı", "egzersiz_siklik", "combobox", {"values": ['Hiç', 'Az', 'Orta', 'Çok']}),
            ("😰 Stres Seviyesi (1-10)", "stres_seviyesi", "spinbox", {"from_": 1, "to": 10, "width": 20}),
            ("🥗 Beslenme Kalitesi (1-10)", "beslenme_kalitesi", "spinbox", {"from_": 1, "to": 10, "width": 20}),
            ("⚖️ BMI", "bmi", "entry", {"width": 20})
        ]
        
        for i, (label_text, key, widget_type, options) in enumerate(fields):
            # Label
            label = tk.Label(form_frame, text=label_text, font=self.fonts['normal'], 
                           bg=self.colors['white'], fg=self.colors['dark'], anchor='w')
            label.grid(row=i, column=0, sticky='w', pady=8, padx=(0, 10))
            
            # Widget
            if widget_type == "spinbox":
                widget = tk.Spinbox(form_frame, **options, font=self.fonts['normal'])
            elif widget_type == "combobox":
                widget = ttk.Combobox(form_frame, state="readonly", font=self.fonts['normal'], **options)
            elif widget_type == "entry":
                widget = tk.Entry(form_frame, font=self.fonts['normal'], **options)
            
            widget.grid(row=i, column=1, sticky='ew', pady=8)
            self.girdiler[key] = widget
        
        form_frame.grid_columnconfigure(1, weight=1)
        
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        # Butonlar frame
        button_frame = tk.Frame(parent, bg=self.colors['white'])
        button_frame.pack(fill=tk.X, padx=20, pady=10)
        
        # Örnek veri butonu
        example_btn = tk.Button(button_frame, text="📋 Örnek Veri Ekle", 
                               command=self.ornek_veri_ekle,
                               bg=self.colors['warning'], fg=self.colors['white'],
                               font=self.fonts['button'], pady=8)
        example_btn.pack(side=tk.LEFT, padx=(0, 10))
        
        # CSV yükle butonu
        csv_btn = tk.Button(button_frame, text="📁 CSV Yükle", 
                           command=self.csv_yukle,
                           bg=self.colors['secondary'], fg=self.colors['white'],
                           font=self.fonts['button'], pady=8)
        csv_btn.pack(side=tk.LEFT, padx=(0, 10))
        
        # Tahmin et butonu
        predict_btn = tk.Button(button_frame, text="🔮 Tahmin Et", 
                               command=self.tahmin_et_click,
                               bg=self.colors['success'], fg=self.colors['white'],
                               font=self.fonts['button'], pady=8)
        predict_btn.pack(side=tk.LEFT, padx=(0, 10))
        
        # Temizle butonu
        clear_btn = tk.Button(button_frame, text="🗑️ Temizle", 
                             command=self.form_temizle,
                             bg=self.colors['danger'], fg=self.colors['white'],
                             font=self.fonts['button'], pady=8)
        clear_btn.pack(side=tk.LEFT)
    
    def create_results_panel(self, parent):
        """Sonuçlar panelini oluşturur"""
        # Panel başlığı
        results_header = tk.Frame(parent, bg=self.colors['success'], height=50)
        results_header.pack(fill=tk.X, padx=2, pady=2)
        results_header.pack_propagate(False)
        
        tk.Label(results_header, text="📈 Tahmin Sonuçları", 
                font=self.fonts['subtitle'], 
                bg=self.colors['success'], 
                fg=self.colors['white']).pack(expand=True)
        
        # Sonuç alanı
        self.results_frame = tk.Frame(parent, bg=self.colors['white'])
        self.results_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Başlangıç mesajı
        welcome_label = tk.Label(self.results_frame, 
                                text="Hasta bilgilerini doldurun ve\n'Tahmin Et' butonuna basın", 
                                font=self.fonts['normal'], 
                                bg=self.colors['white'], 
                                fg=self.colors['dark'])
        welcome_label.pack(expand=True)
        
        # Kayıtlar frame
        self.records_frame = tk.Frame(parent, bg=self.colors['white'])
        self.records_frame.pack(fill=tk.X, padx=20, pady=(0, 20))
        
        # Kayıtlar başlığı
        records_label = tk.Label(self.records_frame, text="💾 Kaydedilen Hasta Kayıtları", 
                                font=self.fonts['subtitle'], 
                                bg=self.colors['white'], fg=self.colors['primary'])
        records_label.pack(pady=(0, 10))
        
        # Kayıtlar listbox
        self.records_listbox = tk.Listbox(self.records_frame, height=8, font=self.fonts['small'])
        self.records_listbox.pack(fill=tk.X, pady=(0, 10))
        
        # Kayıt butonları
        records_btn_frame = tk.Frame(self.records_frame, bg=self.colors['white'])
        records_btn_frame.pack(fill=tk.X)
        
        save_record_btn = tk.Button(records_btn_frame, text="💾 Kaydet", 
                                   command=self.kayit_kaydet,
                                   bg=self.colors['success'], fg=self.colors['white'],
                                   font=self.fonts['button'], pady=5)
        save_record_btn.pack(side=tk.LEFT, padx=(0, 5))
        
        # Kayıtları Gözat butonu (YENİ)
        browse_btn = tk.Button(records_btn_frame, text="👁️ Kayıtları Gözat", 
                              command=self.kayitlari_gozat,
                              bg=self.colors['primary'], fg=self.colors['white'],
                              font=self.fonts['button'], pady=5)
        browse_btn.pack(side=tk.LEFT, padx=(0, 5))
        
        export_btn = tk.Button(records_btn_frame, text="📤 Dışa Aktar", 
                              command=self.kayitlari_disa_aktar,
                              bg=self.colors['secondary'], fg=self.colors['white'],
                              font=self.fonts['button'], pady=5)
        export_btn.pack(side=tk.LEFT, padx=(0, 5))
        
        clear_records_btn = tk.Button(records_btn_frame, text="🗑️ Kayıtları Temizle", 
                                     command=self.kayitlari_temizle,
                                     bg=self.colors['danger'], fg=self.colors['white'],
                                     font=self.fonts['button'], pady=5)
        clear_records_btn.pack(side=tk.LEFT)
    
    def kayitlari_gozat(self):
        """Kayıtları ayrı pencerede gösterir"""
        if not self.saved_records:
            messagebox.showinfo("Bilgi", "Görüntülenecek kayıt bulunamadı!")
            return
        
        # Yeni pencere oluştur
        browse_window = tk.Toplevel(self.root)
        browse_window.title("👁️ Hasta Kayıtlarını Gözat")
        browse_window.geometry("1000x700")
        browse_window.configure(bg=self.colors['white'])
        
        # Ana frame
        main_frame = tk.Frame(browse_window, bg=self.colors['white'])
        main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Başlık
        title_frame = tk.Frame(main_frame, bg=self.colors['primary'], height=60)
        title_frame.pack(fill=tk.X, pady=(0, 20))
        title_frame.pack_propagate(False)
        
        title_label = tk.Label(title_frame, text="👁️ HASTA KAYITLARI", 
                              font=self.fonts['title'], 
                              bg=self.colors['primary'], 
                              fg=self.colors['white'])
        title_label.pack(expand=True)
        
        # İçerik frame'i
        content_frame = tk.Frame(main_frame, bg=self.colors['white'])
        content_frame.pack(fill=tk.BOTH, expand=True)
        
        # Sol panel - Kayıt listesi
        left_panel = tk.Frame(content_frame, bg=self.colors['light'], width=300, relief=tk.RAISED, bd=2)
        left_panel.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        left_panel.pack_propagate(False)
        
        # Liste başlığı
        list_title = tk.Label(left_panel, text="📋 Kayıt Listesi", 
                             font=self.fonts['subtitle'], 
                             bg=self.colors['light'], 
                             fg=self.colors['primary'])
        list_title.pack(pady=10)
        
        # Kayıt listesi
        list_frame = tk.Frame(left_panel, bg=self.colors['light'])
        list_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))
        
        # Scrollbar ile listbox
        list_scrollbar = tk.Scrollbar(list_frame)
        list_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        kayit_listbox = tk.Listbox(list_frame, font=self.fonts['small'],
                                  yscrollcommand=list_scrollbar.set)
        kayit_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        list_scrollbar.config(command=kayit_listbox.yview)
        
        # Kayıtları listeye ekle
        for i, record in enumerate(self.saved_records):
            isim = record.get('isim', 'N/A')
            soyisim = record.get('soyisim', 'N/A')
            tarih = record.get('tarih', 'N/A')
            risk = record.get('tahmin_riski', 'N/A')
            
            display_text = f"{i+1:2d}. {isim} {soyisim}\n    {tarih}\n    Risk: {risk}"
            kayit_listbox.insert(tk.END, display_text)
        
        # Sağ panel - Detay görünümü
        right_panel = tk.Frame(content_frame, bg=self.colors['white'], relief=tk.RAISED, bd=2)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        # Detay başlığı
        detail_title = tk.Label(right_panel, text="📊 Kayıt Detayları", 
                               font=self.fonts['subtitle'], 
                               bg=self.colors['white'], 
                               fg=self.colors['primary'])
        detail_title.pack(pady=10)
        
        # Detay içeriği için scrollable frame
        detail_canvas = tk.Canvas(right_panel, bg=self.colors['white'])
        detail_scrollbar = tk.Scrollbar(right_panel, orient="vertical", command=detail_canvas.yview)
        detail_scrollable_frame = tk.Frame(detail_canvas, bg=self.colors['white'])
        
        detail_scrollable_frame.bind(
            "<Configure>",
            lambda e: detail_canvas.configure(scrollregion=detail_canvas.bbox("all"))
        )
        
        detail_canvas.create_window((0, 0), window=detail_scrollable_frame, anchor="nw")
        detail_canvas.configure(yscrollcommand=detail_scrollbar.set)
        
        detail_canvas.pack(side="left", fill="both", expand=True, padx=10, pady=(0, 10))
        detail_scrollbar.pack(side="right", fill="y")
        
        # Başlangıç mesajı
        default_label = tk.Label(detail_scrollable_frame, 
                                text="Soldaki listeden bir kayıt seçin\nDetayları burada görüntülenecek", 
                                font=self.fonts['normal'], 
                                bg=self.colors['white'], 
                                fg=self.colors['dark'],
                                justify=tk.CENTER)
        default_label.pack(expand=True, pady=50)
        
        def kayit_secildi(event):
            """Kayıt seçildiğinde detayları göster"""
            selection = kayit_listbox.curselection()
            if selection:
                # Önceki widget'ları temizle
                for widget in detail_scrollable_frame.winfo_children():
                    widget.destroy()
                
                # Seçilen kayıt
                selected_index = selection[0]
                record = self.saved_records[selected_index]
                
                # Hasta bilgileri
                hasta_frame = tk.LabelFrame(detail_scrollable_frame, text="👤 Hasta Bilgileri", 
                                           font=self.fonts['subtitle'], 
                                           bg=self.colors['white'], 
                                           fg=self.colors['primary'])
                hasta_frame.pack(fill=tk.X, padx=10, pady=10)
                
                # Hasta bilgilerini göster
                hasta_bilgileri = [
                    ("İsim Soyisim:", f"{record.get('isim', 'N/A')} {record.get('soyisim', 'N/A')}"),
                    ("Yaş:", str(record.get('yas', 'N/A'))),
                    ("Cinsiyet:", record.get('cinsiyet', 'N/A')),
                    ("BMI:", str(record.get('bmi', 'N/A'))),
                    ("Tarih:", record.get('tarih', 'N/A'))
                ]
                
                for i, (label, value) in enumerate(hasta_bilgileri):
                    info_frame = tk.Frame(hasta_frame, bg=self.colors['white'])
                    info_frame.pack(fill=tk.X, padx=5, pady=2)
                    
                    tk.Label(info_frame, text=label, font=self.fonts['normal'], 
                            bg=self.colors['white'], fg=self.colors['dark'], 
                            width=15, anchor='w').pack(side=tk.LEFT)
                    
                    tk.Label(info_frame, text=value, font=self.fonts['normal'], 
                            bg=self.colors['white'], fg=self.colors['primary'], 
                            anchor='w').pack(side=tk.LEFT, padx=(10, 0))
                
                # Risk bilgisi
                risk_frame = tk.LabelFrame(detail_scrollable_frame, text="🎯 Risk Değerlendirmesi", 
                                          font=self.fonts['subtitle'], 
                                          bg=self.colors['white'], 
                                          fg=self.colors['primary'])
                risk_frame.pack(fill=tk.X, padx=10, pady=10)
                
                risk_level = record.get('tahmin_riski', 'N/A')
                risk_colors = {
                    'Düşük': self.colors['success'],
                    'Orta': self.colors['warning'], 
                    'Yüksek': self.colors['danger']
                }
                
                risk_color = risk_colors.get(risk_level, self.colors['secondary'])
                
                risk_label = tk.Label(risk_frame, text=f"ASTIM RİSKİ: {risk_level.upper()}", 
                                     font=self.fonts['title'], 
                                     bg=risk_color, 
                                     fg=self.colors['white'], 
                                     pady=15)
                risk_label.pack(fill=tk.X, padx=5, pady=5)
                
                # Yaşam tarzı bilgileri
                yasam_frame = tk.LabelFrame(detail_scrollable_frame, text="🏃 Yaşam Tarzı Bilgileri", 
                                           font=self.fonts['subtitle'], 
                                           bg=self.colors['white'], 
                                           fg=self.colors['primary'])
                yasam_frame.pack(fill=tk.X, padx=10, pady=10)
                
                yasam_bilgileri = [
                    ("Sigara Kullanımı:", record.get('sigara_kullanimi', 'N/A')),
                    ("Egzersiz Sıklığı:", record.get('egzersiz_siklik', 'N/A')),
                    ("Stres Seviyesi:", f"{record.get('stres_seviyesi', 'N/A')}/10"),
                    ("Beslenme Kalitesi:", f"{record.get('beslenme_kalitesi', 'N/A')}/10"),
                    ("Aile Geçmişi:", record.get('aile_gecmisi_astim', 'N/A')),
                    ("Allerji Geçmişi:", record.get('allerji_gecmisi', 'N/A')),
                    ("Çevresel Faktörler:", record.get('cevresel_faktorler', 'N/A'))
                ]
                
                for i, (label, value) in enumerate(yasam_bilgileri):
                    info_frame = tk.Frame(yasam_frame, bg=self.colors['white'])
                    info_frame.pack(fill=tk.X, padx=5, pady=2)
                    
                    tk.Label(info_frame, text=label, font=self.fonts['normal'], 
                            bg=self.colors['white'], fg=self.colors['dark'], 
                            width=18, anchor='w').pack(side=tk.LEFT)
                    
                    tk.Label(info_frame, text=value, font=self.fonts['normal'], 
                            bg=self.colors['white'], fg=self.colors['primary'], 
                            anchor='w').pack(side=tk.LEFT, padx=(10, 0))
                
                # Buton frame
                button_frame = tk.Frame(detail_scrollable_frame, bg=self.colors['white'])
                button_frame.pack(fill=tk.X, padx=10, pady=20)
                
                # Kayıt sil butonu
                delete_btn = tk.Button(button_frame, text="🗑️ Bu Kaydı Sil", 
                                      command=lambda: self.kayit_sil(selected_index, browse_window),
                                      bg=self.colors['danger'], fg=self.colors['white'],
                                      font=self.fonts['button'], pady=5)
                delete_btn.pack(side=tk.LEFT, padx=(0, 10))
                
                # Forma yükle butonu
                load_btn = tk.Button(button_frame, text="📋 Forma Yükle", 
                                    command=lambda: self.kaydi_forma_yukle(record, browse_window),
                                    bg=self.colors['success'], fg=self.colors['white'],
                                    font=self.fonts['button'], pady=5)
                load_btn.pack(side=tk.LEFT)
        
        # Listbox seçim event'i
        kayit_listbox.bind('<<ListboxSelect>>', kayit_secildi)
        
        # Pencere kapanma event'i
        browse_window.protocol("WM_DELETE_WINDOW", browse_window.destroy)
        
        # İlk kayıdı otomatik seç
        if self.saved_records:
            kayit_listbox.selection_set(0)
            kayit_secildi(None)
    
    def kayit_sil(self, index, parent_window):
        """Seçilen kaydı siler"""
        try:
            if 0 <= index < len(self.saved_records):
                record = self.saved_records[index]
                hasta_adi = f"{record.get('isim', 'N/A')} {record.get('soyisim', 'N/A')}"
                
                response = messagebox.askyesno("Onay", 
                    f"'{hasta_adi}' adlı hastanın kaydını silmek istediğinizden emin misiniz?",
                    parent=parent_window)
                
                if response:
                    del self.saved_records[index]
                    self.kayitlari_guncelle()
                    parent_window.destroy()  # Pencereyi kapat ve yeniden aç
                    self.kayitlari_gozat()
                    self.status_var.set(f"🗑️ Kayıt silindi: {hasta_adi}")
                    messagebox.showinfo("Başarılı", f"'{hasta_adi}' kaydı başarıyla silindi!")
                    
        except Exception as e:
            messagebox.showerror("Silme Hatası", f"Kayıt silinirken hata oluştu:\n{str(e)}")
    
    def kaydi_forma_yukle(self, record, parent_window):
        """Seçilen kaydı ana forma yükler"""
        try:
            # Form alanlarını doldur
            for key, widget in self.girdiler.items():
                if key in record:
                    value = record[key]
                    if hasattr(widget, 'set'):
                        widget.set(str(value))
                    elif hasattr(widget, 'delete'):
                        widget.delete(0, tk.END)
                        widget.insert(0, str(value))
            
            parent_window.destroy()
            hasta_adi = f"{record.get('isim', 'N/A')} {record.get('soyisim', 'N/A')}"
            self.status_var.set(f"📋 Kayıt forma yüklendi: {hasta_adi}")
            messagebox.showinfo("Başarılı", f"'{hasta_adi}' kaydı forma yüklendi!")
            
        except Exception as e:
            messagebox.showerror("Yükleme Hatası", f"Kayıt yüklenirken hata oluştu:\n{str(e)}")
    
    def create_footer(self, parent):
        """Alt bilgi alanını oluşturur"""
        footer_frame = tk.Frame(parent, bg=self.colors['dark'], height=40)
        footer_frame.pack(fill=tk.X)
        footer_frame.pack_propagate(False)
        
        # Sol taraf - durum
        status_label = tk.Label(footer_frame, textvariable=self.status_var,
                               font=self.fonts['small'], 
                               bg=self.colors['dark'], 
                               fg=self.colors['light'])
        status_label.pack(side=tk.LEFT, padx=20)
        
        # Sağ taraf - model bilgisi
        if self.model_trained:
            model_info = f"Model Doğruluğu: %{self.model_accuracy*100:.1f}"
        else:
            model_info = "Model: Hazırlanıyor..."
        
        model_label = tk.Label(footer_frame, text=model_info,
                              font=self.fonts['small'], 
                              bg=self.colors['dark'], 
                              fg=self.colors['light'])
        model_label.pack(side=tk.RIGHT, padx=20)
    
    def form_temizle(self):
        """Form alanlarını temizler"""
        for key, widget in self.girdiler.items():
            if hasattr(widget, 'set'):
                widget.set('')
            elif hasattr(widget, 'delete'):
                widget.delete(0, tk.END)
        
        self.status_var.set("🗑️ Form temizlendi")
    
    def tahmin_et_click(self):
        """Tahmin et butonuna tıklanınca çalışır"""
        try:
            # Form verilerini al
            girdi_verileri = {}
            for key, widget in self.girdiler.items():
                if hasattr(widget, 'get'):
                    value = widget.get()
                    if value == '':
                        messagebox.showwarning("Eksik Bilgi", f"Lütfen {key} alanını doldurun!")
                        return
                    
                    # Sayısal değerleri dönüştür
                    if key in ['yas', 'stres_seviyesi', 'beslenme_kalitesi']:
                        try:
                            girdi_verileri[key] = int(value)
                        except ValueError:
                            messagebox.showerror("Hata", f"{key} alanına geçerli bir sayı girin!")
                            return
                    elif key == 'bmi':
                        try:
                            girdi_verileri[key] = float(value)
                        except ValueError:
                            messagebox.showerror("Hata", f"{key} alanına geçerli bir sayı girin!")
                            return
                    else:
                        girdi_verileri[key] = value
            
            # Tahmin yap
            result = self.tahmin_yap(girdi_verileri)
            
            if isinstance(result, tuple):
                risk_level, probabilities = result
                self.sonuclari_goster(girdi_verileri, risk_level, probabilities)
                self.status_var.set(f"✅ Tahmin tamamlandı - Risk: {risk_level}")
            else:
                messagebox.showerror("Tahmin Hatası", str(result))
                
        except Exception as e:
            messagebox.showerror("Hata", f"Tahmin yapılırken hata oluştu:\n{str(e)}")
    
    def sonuclari_goster(self, girdi_verileri, risk_level, probabilities):
        """Tahmin sonuçlarını gösterir"""
        # Son tahmini sakla
        self.son_tahmin = risk_level
        self.son_girdi_verileri = girdi_verileri
        
        # Önceki sonuçları temizle
        for widget in self.results_frame.winfo_children():
            widget.destroy()
        
        # Hasta bilgileri
        patient_info = f"Hasta: {girdi_verileri.get('isim', 'N/A')} {girdi_verileri.get('soyisim', 'N/A')}"
        patient_label = tk.Label(self.results_frame, text=patient_info,
                               font=self.fonts['subtitle'], 
                               bg=self.colors['white'], 
                               fg=self.colors['primary'])
        patient_label.pack(pady=(0, 20))
        
        # Risk seviyesi
        risk_colors = {
            'Düşük': self.colors['success'],
            'Orta': self.colors['warning'], 
            'Yüksek': self.colors['danger']
        }
        
        risk_color = risk_colors.get(risk_level, self.colors['secondary'])
        risk_text = f"🎯 ASTIM RİSKİ: {risk_level.upper()}"
        
        risk_label = tk.Label(self.results_frame, text=risk_text,
                             font=self.fonts['title'], 
                             bg=risk_color, 
                             fg=self.colors['white'],
                             pady=20, relief=tk.RAISED, bd=3)
        risk_label.pack(fill=tk.X, pady=(0, 20))
        
        # Olasılık dağılımı
        prob_frame = tk.Frame(self.results_frame, bg=self.colors['white'])
        prob_frame.pack(fill=tk.X, pady=(0, 20))
        
        prob_title = tk.Label(prob_frame, text="📊 Risk Olasılık Dağılımı",
                             font=self.fonts['subtitle'], 
                             bg=self.colors['white'], 
                             fg=self.colors['primary'])
        prob_title.pack(pady=(0, 10))
        
        for risk_type, prob in probabilities.items():
            prob_text = f"{risk_type}: %{prob*100:.1f}"
            prob_color = risk_colors.get(risk_type, self.colors['secondary'])
            
            prob_label = tk.Label(prob_frame, text=prob_text,
                                 font=self.fonts['normal'], 
                                 bg=prob_color, 
                                 fg=self.colors['white'],
                                 pady=5, padx=20)
            prob_label.pack(fill=tk.X, pady=2)
        
        # Öneriler
        oneriler = self.oneriler_olustur(risk_level, girdi_verileri)
        
        oneri_frame = tk.Frame(self.results_frame, bg=self.colors['light'], 
                              relief=tk.GROOVE, bd=2)
        oneri_frame.pack(fill=tk.BOTH, expand=True, pady=(20, 0))
        
        oneri_title = tk.Label(oneri_frame, text="💡 Öneriler ve Tavsieler",
                              font=self.fonts['subtitle'], 
                              bg=self.colors['light'], 
                              fg=self.colors['primary'])
        oneri_title.pack(pady=10)
        
        oneri_text = tk.Text(oneri_frame, height=8, font=self.fonts['small'],
                            bg=self.colors['white'], fg=self.colors['dark'],
                            wrap=tk.WORD, state=tk.DISABLED)
        oneri_text.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))
        
        oneri_text.config(state=tk.NORMAL)
        oneri_text.insert(tk.END, oneriler)
        oneri_text.config(state=tk.DISABLED)
    
    def oneriler_olustur(self, risk_level, girdi_verileri):
        """Risk seviyesine göre öneriler oluşturur"""
        oneriler = f"🎯 Risk Seviyesi: {risk_level}\n\n"
        
        if risk_level == 'Yüksek':
            oneriler += "⚠️ YÜKSEK RİSK - ACİL ÖNLEMLER:\n\n"
            oneriler += "• Derhal bir göğüs hastalıkları uzmanına başvurun\n"
            oneriler += "• Düzenli solunum fonksiyon testi yaptırın\n"
            oneriler += "• Allerjen testleri yapılmasını öneririz\n"
            if girdi_verileri.get('sigara_kullanimi') == 'Güncel':
                oneriler += "• SİGARA KULLANMAYI DERHAL BIRAKÍN!\n"
            
            if girdi_verileri.get('sigara_kullanimi') == 'Eski':
                oneriler += "• Sigara bırakma konusunda tebrikler, uzak durmaya devam edin\n"
            
            if int(girdi_verileri.get('stres_seviyesi', 0)) > 7:
                oneriler += "• Stres yönetimi teknikleri öğrenin (meditasyon, yoga)\n"
            
            if girdi_verileri.get('egzersiz_siklik') == 'Hiç':
                oneriler += "• Doktor kontrolünde hafif egzersiz programına başlayın\n"
            
            if girdi_verileri.get('hava_kirliligi') == 'Yüksek':
                oneriler += "• Hava kirliliği yüksek günlerde dışarı çıkmaktan kaçının\n"
                oneriler += "• Evde hava temizleyici kullanın\n"
            
            if float(girdi_verileri.get('bmi', 0)) > 30:
                oneriler += "• Kilo verme programına başlayın\n"
        
        elif risk_level == 'Orta':
            oneriler += "⚠️ ORTA RİSK - ÖNLEYICI TEDBİRLER:\n\n"
            oneriler += "• 6 ayda bir doktor kontrolü yaptırın\n"
            oneriler += "• Çevresel faktörlere dikkat edin\n"
            oneriler += "• Solunum egzersizleri yapın\n"
            oneriler += "• Düzenli egzersiz yapmaya özen gösterin\n"
            
            if girdi_verileri.get('beslenme_kalitesi') and int(girdi_verileri.get('beslenme_kalitesi')) < 7:
                oneriler += "• Beslenme kalitesini artırın (omega-3, antioksidanlar)\n"
            
            if girdi_verileri.get('allerji_gecmisi') == 'Var':
                oneriler += "• Allerjenlerden kaçının\n"
                oneriler += "• Allerji testi yaptırmayı düşünün\n"
            
            if girdi_verileri.get('stres_seviyesi') and int(girdi_verileri.get('stres_seviyesi')) > 5:
                oneriler += "• Stres seviyenizi kontrol altında tutmaya çalışın\n"
            
            if girdi_verileri.get('sigara_kullanimi') == 'Eski':
                oneriler += "• Sigara bırakma konusunda kararlılığınızı sürdürün\n"
        
        else:  # Düşük risk
            oneriler += "✅ DÜŞÜK RİSK - KORUYUCU ÖNLEMLER:\n\n"
            oneriler += "• Mevcut sağlıklı yaşam tarzınızı sürdürün\n"
            oneriler += "• Yıllık genel sağlık kontrolü yaptırın\n"
            oneriler += "• Düzenli egzersiz yapmaya devam edin\n"
            oneriler += "• Stres seviyenizi kontrol altında tutun\n"
            oneriler += "• Dengeli beslenme alışkanlığınızı sürdürün\n"
            
            if girdi_verileri.get('aile_gecmisi') == 'Var':
                oneriler += "• Aile geçmişiniz nedeniyle 2 yılda bir kontrol yaptırın\n"
        
        # Genel öneriler
        oneriler += "\n📋 GENEL TAVSİYELER:\n\n"
        oneriler += "• Kapalı ortamları düzenli havalandırın\n"
        oneriler += "• Ev temizliğinde doğal ürünler kullanın\n"
        oneriler += "• Bol su için ve dengeli beslenin\n"
        oneriler += "• Kaliteli uyku için düzenli uyku saatleri (7-8 saat)\n"
        oneriler += "• Mevsimsel değişikliklerde ekstra dikkatli olun\n"
        oneriler += "• Evcil hayvan alerjilerine dikkat edin\n"
        oneriler += "• İç mekan bitkilerini tercih edin (hava kalitesi için)\n\n"
        
        oneriler += "⚠️ DİKKAT: Bu sonuçlar sadece tahminidir.\n"
        oneriler += "Kesin teşhis için mutlaka doktora başvurun!"
        
        return oneriler
    
    def kayit_kaydet(self):
        """Son tahmini kayıtlara ekler"""
        if not hasattr(self, 'son_tahmin') or not self.son_tahmin:
            messagebox.showwarning("Uyarı", "Kaydedilecek tahmin bulunamadı! Önce bir tahmin yapın.")
            return
        
        try:
            import time
            
            # Yeni kayıt oluştur
            yeni_kayit = self.son_girdi_verileri.copy()
            yeni_kayit['tahmin_riski'] = self.son_tahmin
            yeni_kayit['tarih'] = time.strftime("%d.%m.%Y %H:%M")
            
            # Kayıtlara ekle
            self.saved_records.append(yeni_kayit)
            self.kayitlari_guncelle()
            
            hasta_adi = f"{yeni_kayit.get('isim', 'N/A')} {yeni_kayit.get('soyisim', 'N/A')}"
            self.status_var.set(f"💾 Kayıt eklendi: {hasta_adi}")
            messagebox.showinfo("Başarılı", f"'{hasta_adi}' kaydı başarıyla kaydedildi!")
            
        except Exception as e:
            messagebox.showerror("Kaydetme Hatası", f"Kayıt kaydedilirken hata oluştu:\n{str(e)}")
    
    def kayitlari_guncelle(self):
        """Kayıtlar listboxını günceller"""
        self.records_listbox.delete(0, tk.END)
        
        for i, record in enumerate(self.saved_records):
            isim = record.get('isim', 'N/A')
            soyisim = record.get('soyisim', 'N/A')
            tarih = record.get('tarih', 'N/A')
            risk = record.get('tahmin_riski', 'N/A')
            
            display_text = f"{i+1:2d}. {isim} {soyisim} - {tarih} - Risk: {risk}"
            self.records_listbox.insert(tk.END, display_text)
    
    def kayitlari_disa_aktar(self):
        """Kayıtları CSV dosyasına aktarır"""
        if not self.saved_records:
            messagebox.showinfo("Bilgi", "Aktarılacak kayıt bulunamadı!")
            return
        
        try:
            # Dosya kaydetme dialog'u
            file_path = filedialog.asksaveasfilename(
                defaultextension=".csv",
                filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
                title="Kayıtları Dışa Aktar"
            )
            
            if file_path:
                df = pd.DataFrame(self.saved_records)
                df.to_csv(file_path, index=False, encoding='utf-8')
                
                self.status_var.set(f"📤 {len(self.saved_records)} kayıt dışa aktarıldı")
                messagebox.showinfo("Başarılı", f"Kayıtlar başarıyla aktarıldı:\n{file_path}")
        
        except Exception as e:
            messagebox.showerror("Dışa Aktarma Hatası", f"Kayıtlar aktarılırken hata oluştu:\n{str(e)}")
    
    def kayitlari_temizle(self):
        """Tüm kayıtları temizler"""
        if not self.saved_records:
            messagebox.showinfo("Bilgi", "Temizlenecek kayıt bulunamadı!")
            return
        
        response = messagebox.askyesno("Onay", 
            f"Toplam {len(self.saved_records)} kayıt silinecek.\nEmin misiniz?")
        
        if response:
            self.saved_records.clear()
            self.kayitlari_guncelle()
            self.status_var.set("🗑️ Tüm kayıtlar temizlendi")
            messagebox.showinfo("Başarılı", "Tüm kayıtlar başarıyla temizlendi!")
    
    def calistir(self):
        """Uygulamayı başlatır"""
        try:
            # Pencereyi merkezde aç
            self.root.eval('tk::PlaceWindow . center')
            
            # İkon ayarla (opsiyonel)
            try:
                self.root.iconbitmap('icon.ico')  # Eğer ico dosyası varsa
            except:
                pass
            
            # Uygulama kapanma event'i
            self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
            
            # Ana döngüyü başlat
            self.root.mainloop()
            
        except Exception as e:
            messagebox.showerror("Başlatma Hatası", f"Uygulama başlatılırken hata oluştu:\n{str(e)}")
    
    def on_closing(self):
        """Uygulama kapatılırken çalışır"""
        if self.saved_records:
            response = messagebox.askyesnocancel("Çıkış", 
                "Kaydedilmemiş veriler var. Çıkmadan önce dışa aktarmak ister misiniz?")
            
            if response is True:  # Evet
                self.kayitlari_disa_aktar()
                self.root.destroy()
            elif response is False:  # Hayır
                self.root.destroy()
            # Cancel durumunda hiçbir şey yapma (None)
        else:
            self.root.destroy()
    
    def model_performansini_goster(self):
        """Model performansını grafikle gösterir"""
        if not self.model_trained:
            messagebox.showwarning("Uyarı", "Model henüz eğitilmedi!")
            return
        
        try:
            # Yeni pencere oluştur
            perf_window = tk.Toplevel(self.root)
            perf_window.title("📊 Model Performansı")
            perf_window.geometry("800x600")
            perf_window.configure(bg=self.colors['white'])
            
            # Başlık
            title_label = tk.Label(perf_window, text="📊 Model Performans Analizi", 
                                  font=self.fonts['title'], 
                                  bg=self.colors['white'], 
                                  fg=self.colors['primary'])
            title_label.pack(pady=20)
            
            # Performans bilgileri
            info_frame = tk.Frame(perf_window, bg=self.colors['light'], relief=tk.RAISED, bd=2)
            info_frame.pack(fill=tk.X, padx=20, pady=10)
            
            tk.Label(info_frame, text=f"Model Türü: Random Forest Classifier", 
                    font=self.fonts['normal'], bg=self.colors['light']).pack(pady=5)
            tk.Label(info_frame, text=f"Model Doğruluğu: %{self.model_accuracy*100:.2f}", 
                    font=self.fonts['subtitle'], bg=self.colors['light'], fg=self.colors['success']).pack(pady=5)
            tk.Label(info_frame, text=f"Veri Seti Boyutu: {len(self.data)} kayıt", 
                    font=self.fonts['normal'], bg=self.colors['light']).pack(pady=5)
            tk.Label(info_frame, text=f"Özellik Sayısı: {len(self.feature_names)}", 
                    font=self.fonts['normal'], bg=self.colors['light']).pack(pady=5)
            
            # Özellik önem grafiği (eğer mümkünse)
            try:
                if hasattr(self.model, 'feature_importances_'):
                    # Matplotlib figure oluştur
                    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
                    
                    importances = self.model.feature_importances_
                    feature_names = self.feature_names
                    
                    # Önem sırasına göre sırala
                    indices = np.argsort(importances)[::-1]
                    
                    ax.bar(range(len(importances)), importances[indices])
                    ax.set_xticks(range(len(importances)))
                    ax.set_xticklabels([feature_names[i] for i in indices], rotation=45, ha='right')
                    ax.set_title('Özellik Önem Dereceleri')
                    ax.set_ylabel('Önem Skoru')
                    
                    plt.tight_layout()
                    
                    # Tkinter'a gömme
                    canvas = FigureCanvasTkAgg(fig, perf_window)
                    canvas.draw()
                    canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=20, pady=10)
                    
            except Exception as e:
                error_label = tk.Label(perf_window, text=f"Grafik oluşturulamadı: {str(e)}", 
                                     font=self.fonts['normal'], bg=self.colors['white'], fg=self.colors['danger'])
                error_label.pack(pady=20)
            
            # Kapatma butonu
            close_btn = tk.Button(perf_window, text="Kapat", command=perf_window.destroy,
                                 bg=self.colors['secondary'], fg=self.colors['white'],
                                 font=self.fonts['button'], pady=10)
            close_btn.pack(pady=20)
            
        except Exception as e:
            messagebox.showerror("Grafik Hatası", f"Performans grafiği oluşturulurken hata oluştu:\n{str(e)}")


# Ana uygulama başlatma
def main():
    """Ana fonksiyon - Uygulamayı başlatır"""
    try:
        # Tkinter ayarları
        import sys
        if sys.platform.startswith('win'):
            # Windows'ta DPI uyumluluğu için
            try:
                from ctypes import windll
                windll.shcore.SetProcessDpiAwareness(1)
            except:
                pass
        
        # Uygulamayı başlat
        app = ModernAstimRiskiTahminSistemi()
        app.calistir()
        
    except Exception as e:
        import tkinter.messagebox as mb
        mb.showerror("Kritik Hata", f"Uygulama başlatılamadı:\n{str(e)}")


if __name__ == "__main__":
    main()
            
            
            
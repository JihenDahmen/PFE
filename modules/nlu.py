# ============================================================
#  modules/nlu.py — Natural Language Understanding
#  Stratégie hybride : Modèles ML (ML.ipynb) + Règles regex
#
#  Priorité :
#    1. MLPredictor (TF-IDF + LogisticRegression de ML.ipynb)
#       → issue_type, sentiment, service, wilaya, action, decision
#    2. Règles regex (fallback si modèles non disponibles)
# ============================================================

import re
import logging

logger = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════════
#  Mapping délégation → gouvernorat (pour correction NLU)
#  Si l'user mentionne explicitement une délégation/ville,
#  on corrige la wilaya même si le ML l'a mal prédicte.
# ══════════════════════════════════════════════════════════════
DELEGATION_WILAYA_MAP = {
    # تونس
    "حلق الوادي": "تونس",  "قرطاج": "تونس",    "المرسى": "تونس",
    "الكرم": "تونس",       "التضامن": "تونس",   "العمران": "تونس",
    "باب سويقة": "تونس",   "المدينة": "تونس",   "حي الخضراء": "تونس",
    # أريانة
    "أريانة": "أريانة",    "اريانة": "أريانة",  "رواد": "أريانة",
    "سكرة": "أريانة",      "سيدي ثابت": "أريانة",
    # بن عروس
    "حمام الأنف": "بن عروس", "رادس": "بن عروس",  "المروج": "بن عروس",
    "الزهراء": "بن عروس",    "مقرين": "بن عروس", "بوعرقوب": "بن عروس",
    # منوبة
    "منوبة": "منوبة",       "دوار هيشر": "منوبة", "وادي الليل": "منوبة",
    "برج العامري": "منوبة",
    # زغوان
    "زغوان": "زغوان",       "الفحص": "زغوان",    "بئر مشارقة": "زغوان",
    # نابل
    "نابل": "نابل",         "قليبية": "نابل",     "الحمامات": "نابل",
    "بني خيار": "نابل",     "قربة": "نابل",       "اقليبية": "نابل",
    "أقليبية": "نابل",      "الهوارية": "نابل",
    # بنزرت
    "بنزرت": "بنزرت",       "ماطر": "بنزرت",      "تينجة": "بنزرت",
    "غار الملح": "بنزرت",   "منزل بورقيبة": "بنزرت", "سجنان": "بنزرت",
    "دقاش": "بنزرت",        "دڤاش": "بنزرت",
    # الكاف
    "الكاف": "الكاف",       "تاجروين": "الكاف",   "قعفور": "الكاف",
    "الدهماني": "الكاف",    "طبرقة": "الكاف",
    # سليانة
    "سليانة": "سليانة",     "بوعرادة": "سليانة",  "مكثر": "سليانة",
    "الروحية": "سليانة",    "كسرى": "سليانة",
    # قصرين
    "القصرين": "قصرين",     "قصرين": "قصرين",     "سبيطلة": "قصرين",
    "فريانة": "قصرين",      "جلمة": "قصرين",      "تالة": "قصرين",
    "حيدرة": "قصرين",
    # سيدي بوزيد
    "سيدي بوزيد": "سيدي بوزيد", "الرقاب": "سيدي بوزيد",
    "بئر الحفي": "سيدي بوزيد",  "المكناسي": "سيدي بوزيد",
    # ─── القيروان ─────────────────────────────────────────────
    "القيروان": "القيروان", "بوحجلة": "القيروان",
    "حفوز": "القيروان",     "الوسلاتية": "القيروان",
    "السبيخة": "القيروان",  "نصر الله": "القيروان",
    "العلا": "القيروان",    "الشبيكة": "القيروان",
    "الشراردة": "القيروان",
    # سوسة
    "سوسة": "سوسة",         "أكودة": "سوسة",      "حمام سوسة": "سوسة",
    "بوفيشة": "سوسة",       "النفيضة": "سوسة",    "القلعة الكبرى": "سوسة",
    # المنستير
    "المنستير": "المنستير", "المكنين": "المنستير", "قصر هلال": "المنستير",
    "زرمدين": "المنستير",   "بوحجر": "المنستير",  "الساحلين": "المنستير",
    # المهدية
    "المهدية": "المهدية",   "الجم": "المهدية",    "السواسي": "المهدية",
    "ملولش": "المهدية",
    # صفاقس
    "صفاقس": "صفاقس",       "عقارب": "صفاقس",     "جبنيانة": "صفاقس",
    "العامرة": "صفاقس",
    # قابس
    "قابس": "قابس",         "مطماطة": "قابس",     "الحامة": "قابس",
    "مارث": "قابس",
    # مدنين
    "مدنين": "مدنين",        "جرجيس": "مدنين",    "بنقردان": "مدنين",
    "زرزيس": "مدنين",        "حومة السوق": "مدنين",
    # تطاوين
    "تطاوين": "تطاوين",     "رمادة": "تطاوين",
    # قفصة
    "قفصة": "قفصة",         "الرديف": "قفصة",     "المتلوي": "قفصة",
    "أم العرائس": "قفصة",
    # توزر
    "توزر": "توزر",          "نفطة": "توزر",       "تمغزة": "توزر",
    # جندوبة
    "جندوبة": "جندوبة",      "بوسالم": "جندوبة",   "عين دراهم": "جندوبة",
    "الفرنانة": "جندوبة",    "تبرسق": "جندوبة",
    # باجة
    "باجة": "باجة",          "مجاز الباب": "باجة", "نفزة": "باجة",
    "تيبار": "باجة",
}

# ── Patterns regex (fallback uniquement) ─────────────────────
INTENT_PATTERNS = {
    "عطل في الشبكه":              [r"ريزو|réseau|شبكة|كونيكسيون|4g|5g|3g|سيغنال|signal|باغ|ما عندي شبكة"],
    "بطء في الانترنت":             [r"بطي|lent|ما يمشيش|يقطع|تحميل|تنزيل|débits?|download|upload|vitesse|سرعة"],
    "انقطاع الانترنت":             [r"قطع|coupure|انقطع|ما عندي.*internet|ما فماش.*internet"],
    "مشكله في اشاره الويفي":       [r"وايفي|wifi|wi-fi|بوكس|box|livebox|routeur|راوتر"],
    "مشكله في الدفع":              [r"خلص|paiement|دفع|payé|facture|فاتورة|MyTT|virement|recharge"],
    "اعتراض على الفاتوره":         [r"فاتورة.*غالية|contestation|اعتراض.*فاتورة|مش عادل|erreur.*facture"],
    "استفسار عن الرصيد":           [r"رصيد|solde|كريديت|crédit|ما بقاش|consommation|استهلاك"],
    "استفسار عن العروض":           [r"عرض|offre|forfait|formule|abonnement|أبونمو|promotion"],
    "مشكله في الجوال":             [r"roaming|تجوال|برا|l'étranger|international|données.*itinérance"],
    "تاخير في التركيب":            [r"تركيب|installation|technicien|تقني|تأخير|date.*visite|موعد"],
    "تبديل شريحه":                 [r"sim|شريحة|بدل|remplacement|perdu|مفقودة|cassé|مكسورة"],
    "تغيير الخدمه":                [r"تغيير|changer|migration|upgrader|basculer|formule"],
    "عطب في الجهاز":               [r"جهاز|appareil|décodeur|IPTV|téléviseur|تلفزة|boîtier"],
    "استفسار عن التغطيه":          [r"تغطية|couverture|منطقة|zone|بعيد|rural|campagne|ريف"],
}

STOP_PATTERNS = [
    r"وداعا|باي|بسلامة|yezzi|خلاص|شكرن|merci|au revoir|fin|سلام"
]


class NLUModule:
    """
    Module NLU hybride : ML.ipynb + règles regex de secours.

    Méthode principale : analyze(text) → dict complet
    avec intent, entités, sentiment, localisation, action, décision.
    """

    def __init__(self, config, ml_predictor=None):
        """
        Args:
            config:        Configuration globale
            ml_predictor:  Instance de MLPredictor (peut être None si
                           les modèles ne sont pas encore générés)
        """
        self.config       = config
        self.ml           = ml_predictor  # Injecté depuis voicebot_main.py
        self._patterns    = self._compile_patterns()
        self._stop_re     = re.compile("|".join(STOP_PATTERNS), re.IGNORECASE | re.UNICODE)

        if self.ml and self.ml.is_available:
            logger.info("NLU → Mode ML actif (modèles ML.ipynb chargés).")
        else:
            logger.warning("NLU → Mode règles regex (modèles ML.ipynb non disponibles).")

    # ─────────────────────────────────────────────────────────
    # Compilation des patterns regex
    # ─────────────────────────────────────────────────────────
    def _compile_patterns(self) -> dict:
        """Compile les regex pour de meilleures performances."""
        compiled = {}
        for intent, pats in INTENT_PATTERNS.items():
            compiled[intent] = re.compile("|".join(pats), re.IGNORECASE | re.UNICODE)
        return compiled

    # ─────────────────────────────────────────────────────────
    # Analyse principale
    # ─────────────────────────────────────────────────────────
    def analyze(self, text: str) -> dict:
        """
        Analyse complète d'un utterance client.

        Stratégie :
          - Si MLPredictor disponible → utilise generate_ai_output()
            de ML.ipynb pour toutes les prédictions
          - Sinon → fallback sur les règles regex

        Returns:
            {
                intent, confidence, sentiment, entities,
                wilaya, delegation, action, decision,
                is_stop, text, ml_used
            }
        """
        if not text:
            return self._empty_result(text)

        # Détection mot de clôture (prioritaire dans tous les cas)
        is_stop = bool(self._stop_re.search(self._normalize(text)))
        if is_stop:
            return {**self._empty_result(text), "is_stop": True}

        # ── Voie principale : Modèles ML (ML.ipynb) ───────────
        if self.ml and self.ml.is_available:
            return self._analyze_with_ml(text, is_stop=False)

        # ── Fallback : Règles regex ────────────────────────────
        return self._analyze_with_rules(text, is_stop=False)

    # ─────────────────────────────────────────────────────────
    # Analyse via MLPredictor (mode principal)
    # ─────────────────────────────────────────────────────────
    def _analyze_with_ml(self, text: str, is_stop: bool) -> dict:
        """Utilise les modèles de ML.ipynb pour l'analyse complète."""
        ml_output = self.ml.generate_ai_output(text)

        # Convertir la décision ML en flag d'escalade
        escalate = (ml_output["decision"] == "escalade_agent_humain")

        # Construire les entités ML d'abord
        entities = {
            "wilaya":         ml_output["wilaya"],
            "delegation":     ml_output["delegation"],
            "service_type":   ml_output["service_type"],
            "phone_number":   self._extract_phone(text),
            "transaction_id": self._extract_transaction(text),
        }

        # Correction : si l'user mentionne une ville/délégation dans son texte,
        # on corrige wilaya et delegation (le ML prédit souvent "تونس" par défaut)
        entities = self._fix_location_from_text(text, entities)

        result = {
            # Champs NLU principaux
            "intent":       ml_output["issue_type"],
            "confidence":   ml_output["issue_confidence"],
            "all_intents":  [ml_output["issue_type"]],

            # Sentiment (prédit par ML.ipynb)
            "sentiment":    ml_output["sentiment"],

            # Entités corrigées
            "entities":     entities,

            # Décision et action recommandée
            "action":       ml_output["recommended_action"],
            "ml_response":  ml_output["ml_response"],   # Réponse directe ML
            "escalate":     escalate,
            "decision":     ml_output["decision"],

            # Métadonnées
            "is_stop":      is_stop,
            "text":         text,
            "ml_used":      True,
        }

        logger.debug(
            f"NLU (ML) → intent='{result['intent']}' "
            f"conf={result['confidence']:.2f} "
            f"sentiment='{result['sentiment']}' "
            f"decision='{result['decision']}'"
        )
        return result

    # ─────────────────────────────────────────────────────────
    # Fallback : Règles regex
    # ─────────────────────────────────────────────────────────
    def _analyze_with_rules(self, text: str, is_stop: bool) -> dict:
        """Analyse basée sur les règles regex (fallback)."""
        text_norm      = self._normalize(text)
        matched        = [i for i, p in self._patterns.items() if p.search(text_norm)]
        primary_intent = matched[0] if matched else "غير محدد"
        confidence     = min(0.75, 0.4 + 0.12 * len(matched)) if matched else 0.2

        sentiment      = self._rule_sentiment(text_norm)
        phone          = self._extract_phone(text)
        txn            = self._extract_transaction(text)
        service        = self._rule_service(text_norm)

        entities = {
            "wilaya":         None,
            "delegation":     None,
            "service_type":   service,
            "phone_number":   phone,
            "transaction_id": txn,
        }
        # Correction localisation depuis le texte brut (même en mode règles)
        entities = self._fix_location_from_text(text, entities)

        result = {
            "intent":      primary_intent,
            "confidence":  confidence,
            "all_intents": matched,
            "sentiment":   sentiment,
            "entities":    entities,
            "action":       "",
            "ml_response":  "",
            "escalate":     confidence < 0.5,
            "decision":     "reponse_automatique" if confidence >= 0.5 else "escalade_agent_humain",
            "is_stop":      is_stop,
            "text":         text,
            "ml_used":      False,
        }

        logger.debug(f"NLU (règles) → intent='{primary_intent}' conf={confidence:.2f}")
        return result

    # ─────────────────────────────────────────────────────────
    # Injection du MLPredictor (appelée après son chargement)
    # ─────────────────────────────────────────────────────────
    def set_ml_predictor(self, ml_predictor):
        """
        Permet d'injecter le MLPredictor après l'initialisation.
        Utile si les modèles sont générés en cours d'exécution.
        """
        self.ml = ml_predictor
        if self.ml and self.ml.is_available:
            logger.info("NLU → MLPredictor injecté avec succès.")

    # ─────────────────────────────────────────────────────────
    # Correction de localisation par scan du texte brut
    # ─────────────────────────────────────────────────────────
    def _fix_location_from_text(self, text: str, entities: dict) -> dict:
        """
        Post-traitement : si l'user mentionne explicitement une délégation/ville
        connue dans son texte, on corrige wilaya et delegation dans les entités,
        même si le modèle ML les a mal prédites.

        Priorité : texte brut > prédiction ML (le ML prédit souvent "تونس" par défaut).

        Exemples :
          "بوحجلة" → delegation=بوحجلة, wilaya=القيروان
          "القصرين" → delegation=القصرين, wilaya=قصرين
          "حمام الأنف" → delegation=حمام الأنف, wilaya=بن عروس
        """
        if not text:
            return entities

        # Trier par longueur décroissante pour matcher les noms composés d'abord
        # ex: "منزل بورقيبة" (13 chars) avant "منزل" (4 chars)
        for deleg in sorted(DELEGATION_WILAYA_MAP.keys(), key=len, reverse=True):
            if deleg in text:
                wilaya_found = DELEGATION_WILAYA_MAP[deleg]
                old_wilaya = entities.get("wilaya", "")
                old_deleg  = entities.get("delegation", "")

                # Corriger seulement si le texte est explicite
                entities["delegation"] = deleg
                entities["wilaya"]     = wilaya_found

                if old_wilaya != wilaya_found or old_deleg != deleg:
                    logger.info(
                        f"[NLU] Location corrigée depuis texte : "
                        f"délégation='{old_deleg}'→'{deleg}' "
                        f"wilaya='{old_wilaya}'→'{wilaya_found}'"
                    )
                return entities   # On s'arrête au premier match (le plus long)

        return entities

    # ─────────────────────────────────────────────────────────
    # Utilitaires
    # ─────────────────────────────────────────────────────────
    def _normalize(self, text: str) -> str:
        """Normalisation légère du darija."""
        text = re.sub(r'[؟!،,\.\?\!\:\;\|]', ' ', text)
        return re.sub(r'\s+', ' ', text).strip().lower()

    def _extract_phone(self, text: str) -> str:
        """Extrait un numéro de téléphone tunisien (8 chiffres)."""
        match = re.search(r'\b([259]\d{7})\b', re.sub(r'\s', '', text))
        return match.group(1) if match else None

    def _extract_transaction(self, text: str) -> str:
        """Extrait un identifiant de transaction."""
        match = re.search(r'\b([A-Z]{2,4}\d{6,12})\b', text.upper())
        return match.group(1) if match else None

    def _rule_sentiment(self, text_norm: str) -> str:
        """Sentiment par règles (fallback)."""
        neg = len(re.findall(r"مش|ما|ميش|غضبان|زعلان|خايب|نول|مزيان\sمش", text_norm))
        pos = len(re.findall(r"برابر|مزيان|شكرن|يعيشك|parfait|merci|excellent", text_norm))
        return "سلبي" if neg > pos else ("إيجابي" if pos > 0 else "محايد")

    def _rule_service(self, text_norm: str) -> str:
        """Détection du service par règles (fallback)."""
        if re.search(r"موبيل|mobile|gsm", text_norm):          return "Mobile"
        if re.search(r"adsl|فيكس|fixe", text_norm):             return "ADSL/Fixe"
        if re.search(r"fibre|فيبر", text_norm):                  return "Fibre Optique"
        if re.search(r"5g|4g|ريزو|réseau", text_norm):          return "5G/Réseau"
        if re.search(r"فاتورة|facture|billing", text_norm):     return "Billing"
        return ""

    def _empty_result(self, text: str) -> dict:
        """Résultat vide standard."""
        return {
            "intent": "غير محدد", "confidence": 0.0, "all_intents": [],
            "sentiment": "محايد", "entities": {},
            "action": "", "ml_response": "", "escalate": False,
            "decision": "reponse_automatique",
            "is_stop": False, "text": text, "ml_used": False,
        }

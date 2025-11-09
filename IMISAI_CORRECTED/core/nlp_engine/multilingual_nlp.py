"""
محرك معالجة اللغات الطبيعية المتقدم
يدعم اللغات المتعددة مع تحليل النية والكيانات
"""

import spacy
from transformers import pipeline
import torch
from typing import Dict, List, Any
import logging


class AdvancedNLP:
    """نظام متقدم لمعالجة اللغات الطبيعية متعددة اللغات"""
    
    def __init__(self):
        self.models = {}
        self.logger = logging.getLogger("AdvancedNLP")
        self.setup_models()
    
    def setup_models(self):
        """إعداد النماذج اللغوية"""
        try:
            # تحميل نماذج spaCy
            try:
                self.models['en'] = spacy.load("en_core_web_sm")
            except OSError:
                self.logger.warning("جارٍ تنزيل نموذج spaCy للغة الإنجليزية...")
                import subprocess
                subprocess.run(["python", "-m", "spacy", "download", "en_core_web_sm"], check=True)
                self.models['en'] = spacy.load("en_core_web_sm")
            
            # نماذج التحويل
            self.models['sentiment'] = pipeline("sentiment-analysis", device=-1)
            
            self.logger.info("✅ تم تحميل نماذج NLP بنجاح")
        except Exception as e:
            self.logger.error(f"❌ خطأ في تحميل نماذج NLP: {e}")
    
    def understand_intent(self, text: str, language: str = 'auto') -> Dict[str, Any]:
        """فهم نية المستخدم من النص"""
        try:
            if language == 'auto':
                language = self.detect_language(text)
            
            # تحليل النص
            doc = self.models.get(language, self.models.get('en'))(text)
            
            # استخراج الكيانات
            entities = [(ent.text, ent.label_) for ent in doc.ents]
            
            # تحليل المشاعر
            sentiment = None
            try:
                sentiment = self.models['sentiment'](text[:512])[0]
            except Exception as e:
                self.logger.warning(f"تعذر تحليل المشاعر: {e}")
            
            # تحديد النية
            intent = self.classify_intent(text, language)
            
            return {
                "text": text,
                "language": language,
                "intent": intent,
                "entities": entities,
                "sentiment": sentiment,
                "tokens": [token.text for token in doc],
                "is_question": self.is_question(text),
                "requires_action": self.requires_action(intent)
            }
        except Exception as e:
            self.logger.error(f"خطأ في فهم النية: {e}")
            return {"intent": "unknown", "error": str(e)}
    
    def detect_language(self, text: str) -> str:
        """كشف لغة النص"""
        arabic_chars = set('ءآأؤإئابةتثجحخدذرزسشصضطظعغفقكلمنهوي')
        english_chars = set('abcdefghijklmnopqrstuvwxyz')
        
        arabic_count = sum(1 for char in text if char in arabic_chars)
        english_count = sum(1 for char in text.lower() if char in english_chars)
        
        if arabic_count > english_count:
            return 'ar'
        elif english_count > arabic_count:
            return 'en'
        else:
            return 'en'  # افتراضي
    
    def classify_intent(self, text: str, language: str) -> str:
        """تصنيف نية النص"""
        text_lower = text.lower()
        
        # نوايا التعلم والتطوير
        if any(word in text_lower for word in ['تعلم', 'تعلمي', 'طور', 'طوري', 'أضيف', 'أضيفي', 'learn', 'develop']):
            return "learning_development"
        
        # نوايا معالجة الملفات
        elif any(word in text_lower for word in ['ملف', 'حلل', 'معالجة', 'pdf', 'docx', 'file', 'analyze']):
            return "file_processing"
        
        # نوايا توليد الأكواد
        elif any(word in text_lower for word in ['كود', 'برمجة', 'توليد', 'اصنع', 'اكتب', 'code', 'generate', 'create']):
            return "code_generation"
        
        # نوايا البحث
        elif any(word in text_lower for word in ['ابحث', 'بحث', 'معلومات', 'اعرف', 'search', 'find', 'information']):
            return "knowledge_search"
        
        # نوايا المساعدة
        elif any(word in text_lower for word in ['مساعدة', 'help', 'أوامر', 'commands']):
            return "help"
        
        else:
            return "general_conversation"
    
    def is_question(self, text: str) -> bool:
        """تحديد إذا كان النص سؤالاً"""
        question_words = ['ما', 'ماذا', 'كيف', 'لماذا', 'متى', 'أين', 'من', 'هل',
                         'what', 'how', 'why', 'when', 'where', 'who', 'which']
        text_lower = text.lower()
        return any(text_lower.startswith(word) for word in question_words) or text.endswith('?')
    
    def requires_action(self, intent: str) -> bool:
        """تحديد إذا كانت النية تتطلب إجراء"""
        action_intents = ["learning_development", "file_processing", "code_generation"]
        return intent in action_intents
    
    def generate_response(self, text: str) -> str:
        """توليد رد ذكي"""
        try:
            # رد بسيط بناءً على النية
            intent_result = self.understand_intent(text)
            intent = intent_result.get('intent', 'unknown')
            
            responses = {
                'help': 'أنا هنا لمساعدتك! يمكنني معالجة الملفات، توليد الأكواد، البحث في المعرفة، والمزيد.',
                'general_conversation': 'أنا مساعد ذكي جاهز لمساعدتك. كيف يمكنني خدمتك؟',
                'unknown': 'لم أفهم طلبك بشكل كامل. هل يمكنك توضيحه؟'
            }
            
            return responses.get(intent, 'أنا هنا لمساعدتك! كيف يمكنني خدمتك؟')
        except Exception as e:
            self.logger.error(f"خطأ في توليد الرد: {e}")
            return "أنا هنا لمساعدتك! هل يمكنك توضيح طلبك؟"
    
    def extract_keywords(self, text: str, language: str = 'auto') -> List[str]:
        """استخراج الكلمات المفتاحية"""
        if language == 'auto':
            language = self.detect_language(text)
        
        doc = self.models.get(language, self.models.get('en'))(text)
        keywords = []
        
        for token in doc:
            if (token.pos_ in ['NOUN', 'PROPN', 'VERB'] and 
                not token.is_stop and len(token.text) > 2):
                keywords.append(token.lemma_)
        
        return list(set(keywords))[:10]

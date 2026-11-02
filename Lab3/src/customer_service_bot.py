"""Customer service reply generator that uses few-shot prompting with the OpenAI API."""
import logging
import os
from typing import Dict, List, Optional

from openai import OpenAI

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "gpt-4o-mini"

SYSTEM_MESSAGE = (
    "You are an experienced customer service agent. You write replies that are accurate, "
    "helpful and consistent with the company's example replies."
)

VALID_TONES = {
    "professional": "formal and business-like",
    "friendly": "warm and conversational",
    "formal": "highly polite and structured",
    "empathetic": "understanding and compassionate",
    "apologetic": "takes responsibility and focuses on making things right",
    "concise": "short and direct, only the essential information",
}

EXAMPLE_DATABASE = {
    "refund": [
        {
            "customer": "My product arrived damaged and I want a refund.",
            "response": "I sincerely apologize for the damaged product. I understand this is frustrating. I'll be happy to help process your refund right away. Could you please provide your order number and a photo of the damage? Once received, we'll process your refund within 2-3 business days.",
            "tone": "empathetic",
        },
        {
            "customer": "I want to return my purchase for a refund.",
            "response": "I'll assist you with your refund request. Please provide your order number and the reason for the return. Our refund policy allows returns within 30 days of purchase, and I'll guide you through the process step by step.",
            "tone": "professional",
        },
    ],
    "technical_support": [
        {
            "customer": "The app keeps crashing on my phone.",
            "response": "I understand how frustrating app crashes can be. Let's solve this together. First, could you tell me your phone model and operating system version? Also, have you tried these quick fixes:\n1. Force-stopping the app\n2. Clearing the app cache\n3. Restarting your phone",
            "tone": "friendly",
        },
        {
            "customer": "I can't log into my account.",
            "response": "Thank you for reporting this login issue. To assist you effectively, please confirm:\n1. Are you receiving any specific error messages?\n2. Have you tried resetting your password?\n3. Are you using the correct email address for login?\nThis information will help me provide the most appropriate solution.",
            "tone": "professional",
        },
    ],
    "general_inquiry": [
        {
            "customer": "What are your business hours?",
            "response": "Our customer service team is available Monday through Friday, 9:00 AM to 6:00 PM EST. For urgent matters outside these hours, you can use our 24/7 automated support system on our website or leave a message, and we'll respond on the next business day.",
            "tone": "professional",
        },
        {
            "customer": "Do you ship internationally?",
            "response": "Yes, we're happy to serve our customers worldwide! We ship to most countries through our trusted shipping partners. Shipping costs and delivery times vary by location. Would you like me to check the specific details for your country?",
            "tone": "friendly",
        },
    ],
    "billing": [
        {
            "customer": "I was charged twice for the same order.",
            "response": "I'm very sorry about the duplicate charge. That shouldn't have happened, and I'll make sure it's fixed. Please send me your order number and the last four digits of the card that was charged. Once I confirm the duplicate, I'll refund it, and you'll see the money back on your statement within 5-7 business days.",
            "tone": "apologetic",
        },
        {
            "customer": "How do I update my payment method?",
            "response": "Happy to help! You can update your payment method in a few steps:\n1. Sign in and open Account Settings\n2. Select Billing\n3. Click Edit next to your current card and enter the new details\nYour next charge will use the new card. Let me know if you run into any trouble!",
            "tone": "friendly",
        },
    ],
    "order_status": [
        {
            "customer": "Where is my order? It was supposed to arrive yesterday.",
            "response": "I apologize that your order hasn't arrived on time. I know you were counting on it. If you share your order number, I'll check the latest tracking update with the carrier and tell you exactly where it is. If it's lost, I'll send a replacement right away at no cost.",
            "tone": "apologetic",
        },
        {
            "customer": "Can I change the delivery address for my order?",
            "response": "Yes, if the order hasn't shipped yet. Send me your order number and the new address, and I'll update it. If it has already shipped, I'll ask the carrier to redirect it.",
            "tone": "concise",
        },
    ],
}


class CustomerServiceBot:
    """
    A customer service bot that uses few-shot learning to generate
    appropriate responses to customer inquiries.
    """

    def __init__(self,
                 api_key: Optional[str] = None,
                 model: Optional[str] = None,
                 client=None,
                 temperature: float = 0.4):
        """
        Args:
            api_key: OpenAI API key. Falls back to the OPENAI_API_KEY environment variable
            model: OpenAI model name. Falls back to OPENAI_MODEL, then DEFAULT_MODEL
            client: an already-built client. Tests pass a fake one so no API calls are made
            temperature: lower values give more consistent replies
        """
        self.client = client or OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"),
                                       timeout=30, max_retries=2)
        self.model = model or os.getenv("OPENAI_MODEL", DEFAULT_MODEL)
        self.temperature = temperature
        self.valid_tones = dict(VALID_TONES)
        self.example_database = self._initialize_example_database()

    def _initialize_example_database(self) -> Dict[str, List[Dict]]:
        """Copy the examples so changes on one bot don't affect others"""
        return {category: [dict(ex) for ex in examples]
                for category, examples in EXAMPLE_DATABASE.items()}

    def load_examples(self, category: str) -> List[Dict]:
        """
        Load the examples for a category

        Raises:
            ValueError: If category is invalid
        """
        if category not in self.example_database:
            raise ValueError(f"Invalid category. Must be one of: {list(self.example_database.keys())}")

        return self.example_database[category]

    def select_examples(self,
                        category: str,
                        tone: str,
                        examples: Optional[List[Dict]] = None) -> List[Dict]:
        """Pick up to 2 examples, preferring ones written in the requested tone"""
        if examples is None:
            examples = self.load_examples(category)

        if not examples:
            raise ValueError(f"No examples available for category: {category}")

        tone_matched_examples = [ex for ex in examples if ex.get("tone") == tone]
        if tone_matched_examples:
            return tone_matched_examples[:2]
        return examples[:2]

    def _create_prompt(self,
                       customer_message: str,
                       category: str,
                       tone: str,
                       examples: List[Dict]) -> str:
        """
        Create the prompt. With examples it is a few-shot prompt, with an empty
        list it is a zero-shot prompt
        """
        lines = [
            f"Reply to a customer's {category.replace('_', ' ')} request.",
            f"Tone: {tone} ({self.valid_tones[tone]}).",
            "",
            "Guidelines:",
            "- Acknowledge the customer's issue in the first sentence. If something went wrong on our side, include a sincere apology.",
            "- Explain the process or next steps clearly. Use a numbered list when there are several steps.",
            "- Ask only for the information you need to help, such as an order number.",
            "- Don't invent specific policies, prices or timelines unless they appear in the examples.",
            "- Keep the reply under 150 words. Don't add a signature or placeholder names.",
        ]

        if examples:
            lines += ["", "Examples of high-quality replies. Match their style, structure and level of detail:"]
            for i, example in enumerate(examples, start=1):
                lines += [
                    "",
                    f"Example {i} ({example['tone']} tone)",
                    f"Customer: {example['customer']}",
                    f"Agent: {example['response']}",
                ]

        lines += ["", "Now reply to this customer.", f"Customer: {customer_message.strip()}", "Agent:"]
        return "\n".join(lines)

    def _validate(self, customer_message: str, category: str, tone: str) -> None:
        """Reject bad input before spending an API call on it"""
        if not isinstance(customer_message, str) or not customer_message.strip():
            raise ValueError("Customer message cannot be empty")
        if category not in self.example_database:
            raise ValueError(f"Invalid category. Must be one of: {list(self.example_database.keys())}")
        if tone not in self.valid_tones:
            raise ValueError(f"Invalid tone. Must be one of: {list(self.valid_tones.keys())}")

    def generate_response(self,
                          customer_message: str,
                          category: str,
                          tone: str = "professional",
                          examples: Optional[List[Dict]] = None,
                          use_examples: bool = True) -> str:
        """
        Generate a reply to a customer message

        Args:
            use_examples: False sends a zero-shot prompt, used to compare against few-shot
        """
        self._validate(customer_message, category, tone)

        selected = self.select_examples(category, tone, examples) if use_examples else []
        prompt = self._create_prompt(customer_message, category, tone, selected)

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_MESSAGE},
                    {"role": "user", "content": prompt},
                ],
                temperature=self.temperature,
                max_completion_tokens=300,
            )
        except Exception as e:
            logger.error(f"Error generating response: {str(e)}")
            raise

        content = response.choices[0].message.content
        if not content or not content.strip():
            raise RuntimeError("The model returned an empty reply")
        return content.strip()

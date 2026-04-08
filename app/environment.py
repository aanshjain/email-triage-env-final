from app.models import Observation, Action, Reward
import random


class EmailTriageEnv:

    def __init__(self):
        self.current_email = None
        self.done = False
        self.total_reward = 0.0

    def reset(self):
        subjects = [
            "Meeting at 5",
            "Project update",
            "Invoice pending",
            "Urgent response needed",
            "Discount offer!!!",
        ]

        senders = [
            ("boss", "urgent"),
            ("client", "urgent"),
            ("teammate", "normal"),
            ("hr", "normal"),
            ("unknown", "spam"),
        ]

        emails = []

        for _ in range(3):
            sender, label = random.choice(senders)
            subject = random.choice(subjects)

            emails.append({
                "subject": subject,
                "sender": sender,
                "urgent": "urgent" in subject.lower() or sender in ["boss","client"],
                "attachment": random.choice([True, False]),
                "label": label
            })

        self.emails = emails
        self.index = 0
        self.done = False
        self.total_reward = 0.0
        self.current_email = self.emails[self.index]

        return Observation(
            email_subject=self.current_email["subject"],
            sender=self.current_email["sender"],
            contains_keyword_urgent=self.current_email["urgent"],
            contains_attachment=self.current_email["attachment"],
        )

    def step(self, action: Action):
        correct_label = self.current_email["label"]

        if action.label == correct_label:
            reward = 1.0
        elif action.label == "normal":
            reward = 0.3
        else:
            reward = -0.5

        self.total_reward += reward
        self.index += 1
        if self.index >= len(self.emails):
            self.done = True
        else:
            self.current_email = self.emails[self.index]

        return (
            Observation(
                email_subject=self.current_email["subject"],
                sender=self.current_email["sender"],
                contains_keyword_urgent=self.current_email["urgent"],
                contains_attachment=self.current_email["attachment"],
            ),
            Reward(score=reward),
            self.done,
            {},
        )

    def state(self):
        return {
            "current_email": self.current_email,
            "index": self.index,
            "total_reward": self.total_reward,
            "done": self.done,
        }

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from deskmate.db.models import Employee, User

DEMO_EMPLOYEES: list[dict[str, object]] = [
    {
        "external_id": "api:demo",
        "role": "employee",
        "full_name": "Алексей Соколов",
        "email": "a.sokolov@company.ru",
        "department": "Разработка",
        "position": "Backend-разработчик",
        "manager_name": "Дмитрий Волков",
        "vacation_days_left": 18,
        "office_location": "Москва, 4 этаж, рабочее место 412",
    },
    {
        "external_id": "api:admin",
        "role": "admin",
        "full_name": "Ольга Морозова",
        "email": "o.morozova@company.ru",
        "department": "IT-поддержка",
        "position": "Руководитель Service Desk",
        "manager_name": "Сергей Кузнецов",
        "vacation_days_left": 12,
        "office_location": "Москва, 3 этаж, кабинет 305",
    },
    {
        "external_id": None,
        "role": None,
        "full_name": "Дмитрий Волков",
        "email": "d.volkov@company.ru",
        "department": "Разработка",
        "position": "Руководитель команды платформы",
        "manager_name": "Сергей Кузнецов",
        "vacation_days_left": 9,
        "office_location": "Москва, 4 этаж, кабинет 401",
    },
    {
        "external_id": None,
        "role": None,
        "full_name": "Елена Петрова",
        "email": "e.petrova@company.ru",
        "department": "HR",
        "position": "HR-бизнес-партнёр",
        "manager_name": "Мария Орлова",
        "vacation_days_left": 24,
        "office_location": "Москва, 2 этаж, кабинет 210",
    },
    {
        "external_id": None,
        "role": None,
        "full_name": "Игорь Смирнов",
        "email": "i.smirnov@company.ru",
        "department": "IT-поддержка",
        "position": "Системный администратор",
        "manager_name": "Ольга Морозова",
        "vacation_days_left": 15,
        "office_location": "Москва, 3 этаж, кабинет 302",
    },
    {
        "external_id": None,
        "role": None,
        "full_name": "Наталья Козлова",
        "email": "n.kozlova@company.ru",
        "department": "Бухгалтерия",
        "position": "Специалист по расчёту зарплаты и командировок",
        "manager_name": "Татьяна Белова",
        "vacation_days_left": 20,
        "office_location": "Москва, 2 этаж, кабинет 218",
    },
    {
        "external_id": None,
        "role": None,
        "full_name": "Максим Новиков",
        "email": "m.novikov@company.ru",
        "department": "Информационная безопасность",
        "position": "Инженер ИБ",
        "manager_name": "Сергей Кузнецов",
        "vacation_days_left": 28,
        "office_location": "Санкт-Петербург, 5 этаж",
    },
    {
        "external_id": None,
        "role": None,
        "full_name": "Анна Фёдорова",
        "email": "a.fedorova@company.ru",
        "department": "Административно-хозяйственный отдел",
        "position": "Офис-менеджер",
        "manager_name": "Мария Орлова",
        "vacation_days_left": 14,
        "office_location": "Москва, 1 этаж, ресепшен",
    },
]


async def seed_employees(session: AsyncSession) -> int:
    """Idempotently seed the HR directory and demo users (`api:demo`, `api:admin`).

    Returns the number of newly inserted employee rows.
    """
    inserted = 0
    for item in DEMO_EMPLOYEES:
        user_id: int | None = None
        external_id = item["external_id"]
        if isinstance(external_id, str):
            user = await session.scalar(select(User).where(User.external_id == external_id))
            if user is None:
                user = User(
                    external_id=external_id,
                    full_name=str(item["full_name"]),
                    role=str(item["role"]),
                )
                session.add(user)
                await session.flush()
            user_id = user.id

        email = str(item["email"])
        existing = await session.scalar(select(Employee).where(Employee.email == email))
        if existing is None:
            session.add(
                Employee(
                    user_id=user_id,
                    full_name=str(item["full_name"]),
                    email=email,
                    department=str(item["department"]),
                    position=str(item["position"]),
                    manager_name=str(item["manager_name"]) if item["manager_name"] else None,
                    vacation_days_left=int(item["vacation_days_left"]),  # type: ignore[arg-type]
                    office_location=str(item["office_location"]),
                )
            )
            inserted += 1
        elif user_id is not None and existing.user_id is None:
            existing.user_id = user_id

    await session.flush()
    return inserted

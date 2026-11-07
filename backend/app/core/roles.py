import enum


class Role(str, enum.Enum):
    customer = "customer"
    staff = "staff"      # human support person
    admin = "admin"      # human who manages the system and assigns tickets


STAFF_ROLES = (Role.staff.value, Role.admin.value)
"""Display-only names. Never rewrite the category used for object matching."""
import re


NAME_FIELDS = ('semantic_name', 'category_zh', 'display_name_zh', 'category_label_zh')
_CHINESE = re.compile(r'[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]')


CATEGORY_ZH_MAP = {
    'access control panel': '门禁面板',
    'air conditioner': '空调',
    'baseboard': '踢脚线',
    'black flight case': '黑色航空箱',
    'blue chair': '蓝色椅子',
    'cardboard box': '纸箱',
    'ceiling light': '顶灯',
    'ceiling spotlights': '天花板射灯',
    'ceiling vent': '天花板通风口',
    'door frame': '门框',
    'door sign': '门牌',
    'doorway': '门洞',
    'dropoff point': '送客点',
    'emergency exit sign': '安全出口指示牌',
    'fire hydrant cabinet': '消防栓箱',
    'glass coffee table': '玻璃茶几',
    'glass door': '玻璃门',
    'glass table': '玻璃茶几',
    'glass_table': '玻璃桌',
    'guest drop-off point': '送客点',
    'guest pickup point': '接客点',
    'leather armchair': '皮质扶手椅',
    'light stand': '灯架',
    'notice board': '公告牌',
    'ordinary office door': '普通办公室门',
    'door_panel': '门板',
    'paper wall poster': '纸质墙面海报',
    'pegboard': '洞洞板',
    'pickup point': '接客点',
    'potted plant': '盆栽',
    'robot': '机器人',
    'shrub or bush': '灌木',
    'silver elevator door': '银色电梯门',
    'white utility table': '白色工作台',
    'window': '窗户',
    'wooden storage cabinet': '木质储物柜',
    'wooden crate': '木箱',
    'wooden study desk': '木质书桌',
    'chair': '椅子',
    'coffee table': '茶几',
    'desk': '办公桌',
    'dining table': '餐桌',
    'elevator display': '电梯显示屏',
    'plant': '植物',
    'sofa': '沙发',
    'table': '桌子',
    'thermos': '保温杯',
    'whiteboard': '白板',
    'cabinet': '柜子',
    'case': '箱子',
    'shelf': '置物架',
    'platform trolley': '平台推车',
}


def category_display_label(category):
    """Class label only, never an individual object's semantic/manual name."""
    if not isinstance(category, str) or not category.strip():
        return None
    key = re.sub(r'\s+', ' ', category.strip().lower())
    return CATEGORY_ZH_MAP.get(key) or CATEGORY_ZH_MAP.get(key.replace('_', ' ')) or category.strip()


def object_display_name(obj, *, category_label=None, default='物体'):
    """Prefer Chinese, keeping explicit names ahead of generated class labels.

    Preserve legacy category_zh names (which may be manually named locations)
    before the generated display_name_zh. English names remain a fallback only;
    callers retain the original object and category for matching and storage.
    """
    values = [obj.get(field) for field in NAME_FIELDS]
    values.extend((category_label, category_display_label(obj.get('category')), obj.get('category')))
    names = [value.strip() for value in values if isinstance(value, str) and value.strip()]
    return next((name for name in names if _CHINESE.search(name)), names[0] if names else default)

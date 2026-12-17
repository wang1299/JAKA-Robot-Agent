import re
aliases={
 '消防栓箱 消防柜 消火栓 消火栓箱':'fire hydrant cabinet','灭火器':'fire extinguisher','标志牌 指示牌':'sign',
 '灌木 植物':'plant','扶手椅':'armchair','沙发':'sofa','黑色航空箱 航空箱':'flight case','木柜':'wooden cabinet',
 '纸巾包 纸巾袋':'tissue packet','充电宝':'power bank','鼠标垫':'mouse pad','标牌':'sign','门牌 门牌号':'door number sign',
 '鼠标 电脑鼠标 无线鼠标':'computer mouse','水杯 杯子 杯 咖啡杯 马克杯':'cup','水瓶 瓶子 瓶 矿泉水 矿泉水瓶 塑料瓶 饮料瓶':'bottle',
 '钥匙 钥匙串 门钥匙 金属钥匙':'metal key','钥匙扣':'keychain','手机 移动电话 智能手机':'cell phone','遥控器 遥控':'remote control',
 '键盘 电脑键盘':'keyboard','耳机 头戴耳机':'headphones','无线耳机 耳塞':'earbuds','眼镜':'eyeglasses','剪刀':'scissors',
 '书 书本':'book','笔 铅笔 圆珠笔 签字笔':'pen','本子 笔记本 记事本':'notebook','笔记本电脑 电脑':'laptop',
 '充电器 充电头':'charger','充电线 数据线 电线':'cable','插排 插线板 排插':'power strip','插座 墙壁插座':'power outlet',
 '胶带 透明胶':'tape roll','便签 便利贴':'sticky note','文件夹':'folder','白板擦 板擦':'whiteboard eraser','马克笔 白板笔':'marker pen',
 '纸巾 纸巾盒 抽纸':'tissue box','纸杯':'paper cup','保温杯':'thermos bottle','背包 书包':'backpack','纸箱 纸盒':'cardboard box',
 '包 手提包':'bag','手表':'watch','硬币':'coin','雨伞':'umbrella','水壶':'kettle','玩具':'toy','乒乓球':'ping pong ball',
 'U盘 u盘 优盘':'USB flash drive','身份证件卡 卡片 工牌':'card','螺丝 螺丝钉':'screw','胶棒':'glue stick',
 '盆栽 花盆':'potted plant','门把手 把手':'door handle','门禁 门禁机 门禁面板':'access control keypad','开关 电灯开关':'light switch',
 '白板':'whiteboard','蓝色椅子 蓝椅子':'blue chair','茶几 玻璃茶几':'coffee table','桌子 桌 办公桌':'desk','显示器 屏幕':'monitor',
 '椅子':'chair','路由器':'router','相机 摄像头':'camera','花瓶':'vase','帽子':'hat','可乐 易拉罐':'soda can','垃圾桶':'trash can',
 '胶水':'glue bottle','手套':'gloves','眼镜盒':'glasses case','橡皮 橡皮擦':'eraser','纸张 纸':'sheet of paper','电池':'battery',
 '文件袋':'document pouch','订书机':'stapler','计算器':'calculator','钱包':'wallet','水壶瓶':'water bottle','风扇':'fan',
}
ZH={z.lower():v.lower() for k,v in aliases.items() for z in k.split()}
COLORS={'黑':'black','白':'white','红':'red','蓝':'blue','黄':'yellow','绿':'green','紫':'purple','橙':'orange','银':'silver','灰':'gray','粉':'pink','棕':'brown'}
def basic(text):
    s=' '.join(text.lower().strip().split())
    if s in ZH:return ZH[s]
    if re.fullmatch(r'[a-z][a-z0-9 -]{0,56}',s):return s
    m=re.fullmatch(r'([黑白红蓝黄绿紫橙银灰粉棕])色?的?\s*(.+)',s)
    if m and m[2] in ZH:return COLORS[m[1]]+' '+ZH[m[2]]
    raise ValueError('暂未收录这个中文词。请换成英文物品名，例如 USB cable，或选择下方示例。')

def translate(name):
    words={'机器人':'robot','办公椅':'office chair','办公室门':'office door','手提袋':'tote bag','外套':'jacket','鼠标垫':'mouse pad','打印机':'printer','通风口':'vent','硬壳箱':'hard case','白色工作台':'white work table','盒子':'box','白色盒子':'white box','人物':'person'}
    return words.get(name) or basic(name)
